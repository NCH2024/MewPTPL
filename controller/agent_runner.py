import base64
import io
import json
import threading
import time
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ai.dataset import LENGTH, is_holdout
from ai.inference import Action, Inference
from config.preferences import MOVES
from controller.input_executor import DRY, FULL, MODES, SEMI, InputExecutor, filtered
from overlay.detection import Detector
from overlay.render import Frame, draw, prediction_line, rectangles
from overlay.tracking import Tracker
from safety.safety_manager import SafetyManager


@dataclass(frozen=True)
class Status:
    message: str = "Sẵn sàng"
    safety: str = "UNKNOWN"
    reason: str = "Chưa kiểm tra"
    prediction: str = "—"
    output: str = "—"
    fps: float = 0
    ms: float = 0
    icon: str = ""
    objects: str = ""
    input_info: str = ""
    context: str = ""
    candidates: str = ""
    recorded: str = ""
    performance: str = ""
    preview: str = ""
    replaying: bool = False


def format_objects(tracks, boxes, detector) -> str:
    items = tracks or boxes
    if not items:
        base = (
            "Chưa khớp đối tượng"
            if detector and (detector.regions or detector.patterns or detector.names)
            else "Chưa có mẫu trong data/overlay"
        )
        return f"ONNX vùng · {base}" if detector and detector.regions else base
    rects = rectangles(items, (320, 180))
    parts = []
    for item, (l, t, r, b) in zip(items, rects):
        tag = getattr(item, "tag", item.label)
        parts.append(f"{tag} [{l},{t},{r},{b}] {item.score:.2f}")
    text = " · ".join(parts)
    if detector and detector.regions:
        text = "ONNX vùng · " + text
    return text


def format_candidates(policy, gate_note: str = "") -> str:
    raw = getattr(policy, "candidates", ())
    if not isinstance(raw, tuple) or not raw:
        return gate_note or "Đang tích lũy đủ 8 khung…"
    top = " · ".join(f"{name} {prob:.0%}" for name, prob in raw)
    return f"{top} ({gate_note})" if gate_note else top


def format_perf(provider: str, timings) -> str:
    clean = provider.replace("ExecutionProvider", "")
    if not timings:
        return clean
    p50, p95 = np.percentile(timings, [50, 95])
    return f"{clean} · P50 {p50:.0f} ms · P95 {p95:.0f} ms"


def render_preview(rgb: np.ndarray, frame: Frame) -> str:
    h, w = rgb.shape[:2]
    base = Image.fromarray(rgb)
    layer = draw(frame, (w, h), None)
    mask = layer.convert("L").point(lambda p: 255 if p else 0)
    merged = Image.composite(layer, base, mask)
    merged.thumbnail((480, 270), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    merged.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class AgentRunner:
    def __init__(self, desktop):
        self.desktop = desktop
        self.status = Status()
        self.thread = None
        self.executor = None
        self.stop = threading.Event()
        self.lock = threading.RLock()

    @property
    def active(self):
        return bool(self.thread and self.thread.is_alive())

    def start(self, target, folder, mode, prefs, cuda=False):
        with self.lock:
            if self.active or mode not in MODES or not target or not folder:
                raise ValueError("Hãy chọn cửa sổ và model hợp lệ")
            if mode != DRY and prefs.layout == "planet":
                raise ValueError("Bản đồ M chỉ hỗ trợ Dry-Run. Đóng M sẽ mất định vị.")
            if mode != DRY and not (
                prefs.reference
                and prefs.map_roi
                and prefs.player
                and (prefs.zones or any(m.get("anchor") for m in prefs.markers))
            ):
                raise ValueError("Cần hiệu chỉnh bản đồ và đăng ký vùng cấm hoặc mốc")
            self.stop = threading.Event()
            self.executor = None
            self.status = Status("Đang nạp model…")
            self.thread = threading.Thread(
                target=self.run,
                args=(target, folder, mode, deepcopy(prefs), cuda),
                daemon=True,
            )
            self.thread.start()

    def start_replay(self, session_folder, model_folder, prefs, cuda=False):
        with self.lock:
            if self.active or not session_folder or not model_folder:
                raise ValueError("Hãy chọn phiên ghi và model hợp lệ")
            session_path = Path(session_folder)
            if is_holdout(session_path):
                raise ValueError("Phiên trong holdout được khóa, không dùng phát lại.")
            if not (session_path / "actions.jsonl").is_file():
                raise ValueError("Không tìm thấy actions.jsonl trong phiên đã chọn")
            self.stop = threading.Event()
            self.executor = None
            self.status = Status(
                f"Đang nạp phát lại {session_path.name}…", replaying=True
            )
            self.thread = threading.Thread(
                target=self.run_replay,
                args=(session_path, Path(model_folder), deepcopy(prefs), cuda),
                daemon=True,
            )
            self.thread.start()

    def halt(self):
        with self.lock:
            self.stop.set()
            if self.executor:
                self.executor.abort()
            self.status = Status("Đã dừng", "EMERGENCY", "Đã hủy lệnh")

    def run(self, target, folder, mode, prefs, cuda):
        watchdog = None
        overlay = detector = None
        try:
            safety = SafetyManager(prefs)
            policy = Inference(folder, cuda)
            if mode != DRY and policy.pilot:
                raise ValueError("Mô hình thử nghiệm chỉ hỗ trợ Dry-Run.")
            if self.stop.is_set():
                return
            self.status = Status("Chuyển sang cửa sổ game trong 15 giây")
            deadline = time.monotonic() + 15
            while not self.stop.is_set() and not self.desktop.focus(target):
                if time.monotonic() > deadline:
                    raise TimeoutError("Chưa chọn cửa sổ game ở phía trước")
                self.stop.wait(0.05)
            if self.stop.is_set():
                return
            rect = self.desktop.rect(target)

            def focus():
                return self.desktop.focus(target) and rect == self.desktop.rect(target)

            if mode != DRY:
                self.executor = InputExecutor(
                    self.desktop.WindowsInput(target), focus, self.stop
                )
                watchdog = threading.Thread(target=self.executor.watch, daemon=True)
                watchdog.start()
            with self.desktop.capture() as camera:
                if (
                    mode == DRY
                    and prefs.overlay
                    and hasattr(self.desktop, "GameOverlay")
                ):
                    if prefs.overlay_boxes:
                        detector = Detector(cuda=True) if cuda else Detector()
                    overlay = self.desktop.GameOverlay(
                        self.desktop, rect, focus, self.stop
                    )
                    overlay.start(camera)
                self.loop(
                    camera, rect, focus, mode, prefs, policy, safety, overlay, detector
                )
        except Exception as exc:  # noqa: BLE001 - contain all failures at the thread boundary
            self.status = Status(f"Dừng · {exc}")
        finally:
            self.stop.set()
            if overlay:
                overlay.close()
            if detector:
                detector.close()
            if self.executor:
                self.executor.release()
            if watchdog:
                watchdog.join(timeout=0.5)
            if self.executor and self.executor.failure:
                self.status = Status(self.executor.failure, "EMERGENCY")

    def loop(
        self,
        camera,
        rect,
        focus,
        mode,
        prefs,
        policy,
        safety,
        overlay=None,
        detector=None,
    ):
        previous = Action()
        last = None
        seen = 0
        tracker = Tracker()
        timings = deque(maxlen=60)
        while not self.stop.is_set():
            tick = time.monotonic()
            if not focus():
                raise RuntimeError("Cửa sổ đã đổi hoặc mất focus")
            rgb = np.asarray(self.desktop.grab(camera, rect))
            if not focus():
                raise RuntimeError("Cửa sổ đã đổi hoặc mất focus")
            moves = (
                self.executor.moving()
                if self.executor
                else previous.held.intersection(MOVES)
            )
            moving = mode != SEMI and bool(moves)
            decision = safety.check(rgb, tick, moving)
            if not decision.allowed and self.executor:
                self.executor.release()
                note = "Quay đầu thủ công" if decision.turn_back else "Cần kiểm tra"
                self.status = Status(note, decision.state, decision.reason)
                if (
                    decision.state == "STUCK"
                    and mode == FULL
                    and decision.clearance >= 2
                    and safety.attempts <= 3
                    and prefs.camera != "off"
                    and moves
                    and self.recover(camera, rect, focus, prefs, safety, moves)
                ):
                    policy.frames.clear()
                    policy.history.clear()
                    tracker.reset()
                    previous = Action()
                    continue
                return
            raw_prediction = policy.predict(rgb, previous, prefs.icon_roi)
            seen += 1
            boxes = detector.detect(rgb) if detector else ()
            ctx = tracker.update(boxes, rgb, tick)
            gate_note = ""
            prediction = raw_prediction
            if mode == DRY and getattr(policy, "require_pickup_hud", False) is True:
                prediction, gate_note = policy.refine(
                    raw_prediction,
                    boxes,
                    ctx.scene,
                    has_detector=detector is not None,
                )
            if self.stop.is_set():
                return
            # After inference, recheck the current map before committing any OS input.
            if self.executor and (
                prediction.held or prediction.taps or any(prediction.mouse)
            ):
                if not focus():
                    raise RuntimeError("Mất focus trước khi gửi lệnh")
                decision = safety.blocker.check(
                    np.asarray(self.desktop.grab(camera, rect))
                )
                if not decision.allowed:
                    self.executor.release()
                    self.status = Status(
                        "Quay đầu thủ công" if decision.turn_back else "Cần kiểm tra",
                        decision.state,
                        decision.reason,
                        prediction.describe(),
                    )
                    return
            command = filtered(prediction, mode, prefs, decision)
            if self.executor:
                self.executor.apply(command, decision, tick)
                if self.stop.is_set():
                    return
            elapsed = time.monotonic() - tick
            timings.append(elapsed * 1000)
            fps = 0 if last is None else 1 / max(0.001, tick - last)
            objects = format_objects(ctx.tracks, boxes, detector) if detector else ""
            if overlay:
                overlay.check()
                if not focus():
                    raise RuntimeError("Cửa sổ đã đổi hoặc mất focus")
                overlay.frame = Frame(
                    tick,
                    prediction_line(prediction, boxes),
                    decision.state,
                    decision.reason,
                    boxes,
                    fps,
                    elapsed * 1000,
                    seen >= LENGTH,
                    tracks=ctx.tracks,
                    context=ctx.summary,
                )
            sent_text = "0 lệnh gửi (Dry-Run)" if mode == DRY else command.describe()
            self.status = Status(
                f"{mode} · {policy.provider.replace('ExecutionProvider', '')}",
                decision.state,
                decision.reason,
                prediction.describe(),
                sent_text if mode == DRY and gate_note else command.describe(),
                fps,
                elapsed * 1000,
                policy.icon,
                objects,
                input_info=(
                    f"Trực tiếp · #{seen} · {rgb.shape[1]}×{rgb.shape[0]} · "
                    f"{fps:.1f}/{policy.fps} FPS"
                ),
                context=(
                    f"{ctx.summary} · đổi mã {ctx.id_switches}"
                    if detector
                    else ctx.scene
                ),
                candidates=format_candidates(policy, gate_note),
                recorded="0 lệnh gửi" if mode == DRY else "",
                performance=format_perf(policy.provider, timings),
            )
            last = tick
            previous = raw_prediction if mode == DRY else command
            self.stop.wait(max(0, 1 / policy.fps - elapsed))

    def run_replay(self, session_folder: Path, model_folder: Path, prefs, cuda: bool):
        """Pure offline observation replay: never creates or calls OS input devices."""
        detector = None
        try:
            rows = [
                json.loads(line)
                for line in (session_folder / "actions.jsonl")
                .read_text(encoding="utf8")
                .splitlines()
                if line.strip()
            ]
            if not rows:
                raise ValueError("Phiên ghi rỗng")
            safety = SafetyManager(prefs)
            policy = Inference(model_folder, cuda)
            detector = Detector(cuda=True) if cuda else Detector()
            tracker = Tracker()
            timings = deque(maxlen=60)
            previous = Action()
            last = None
            total = len(rows)

            for idx, row in enumerate(rows, 1):
                if self.stop.is_set():
                    return
                tick = time.monotonic()
                img_path = (session_folder / row["image"]).resolve()
                if (
                    img_path.parent != session_folder.resolve()
                    or not img_path.is_file()
                ):
                    raise ValueError(f"Thiếu ảnh {row.get('image')}")
                with Image.open(img_path) as im:
                    rgb = np.asarray(im.convert("RGB"))
                rec_held = frozenset(row.get("keys", ()))
                rec_taps = frozenset(k for _, k, down in row.get("events", ()) if down)
                rec_mouse = tuple(row.get("mouse", (0, 0)))
                rec_action = Action(rec_held, rec_taps, rec_mouse)

                decision = safety.check(rgb, tick, False)
                raw_pred = policy.predict(rgb, previous, prefs.icon_roi)
                boxes = detector.detect(rgb)
                t_sec = float(row.get("t_ms", idx * 100.0)) / 1000.0
                ctx = tracker.update(boxes, rgb, t_sec, rec_held | rec_taps)
                if ctx.scene != "Cảnh chơi":
                    policy.frames.clear()
                    policy.history.clear()
                    previous = Action()
                pred, gate_note = policy.refine(
                    raw_pred, boxes, ctx.scene, has_detector=True
                )
                elapsed_ms = (time.monotonic() - tick) * 1000
                timings.append(elapsed_ms)
                fps = 0.0 if last is None else 1.0 / max(0.001, tick - last)
                last = tick
                frame = Frame(
                    tick,
                    prediction_line(pred, boxes),
                    decision.state,
                    decision.reason,
                    boxes,
                    fps,
                    elapsed_ms,
                    idx >= LENGTH,
                    tracks=ctx.tracks,
                    context=ctx.summary,
                )
                preview_b64 = render_preview(rgb, frame)
                rec_fps = int(row.get("fps", policy.fps))
                self.status = Status(
                    f"Quan sát phát lại · {session_folder.name}",
                    decision.state,
                    decision.reason,
                    pred.describe(),
                    "0 lệnh gửi (Phát lại)",
                    fps,
                    elapsed_ms,
                    policy.icon,
                    format_objects(ctx.tracks, boxes, detector),
                    input_info=(
                        f"Phát lại {session_folder.name} · khung {idx}/{total} · "
                        f"{rgb.shape[1]}×{rgb.shape[0]} · {fps:.1f}/{rec_fps} FPS"
                    ),
                    context=f"{ctx.summary} · đổi mã {ctx.id_switches}",
                    candidates=format_candidates(policy, gate_note),
                    recorded=f"Người chơi: {rec_action.describe()} · 0 lệnh gửi",
                    performance=format_perf(policy.provider, timings),
                    preview=preview_b64,
                    replaying=True,
                )
                if ctx.scene == "Cảnh chơi":
                    previous = raw_pred
                self.stop.wait(max(0.0, 1.0 / max(5, rec_fps) - elapsed_ms / 1000.0))
            self.status = Status(
                f"Đã phát xong {session_folder.name} ({total} khung)",
                self.status.safety,
                self.status.reason,
                self.status.prediction,
                "0 lệnh gửi",
                self.status.fps,
                self.status.ms,
                self.status.icon,
                self.status.objects,
                input_info=self.status.input_info,
                context=self.status.context,
                candidates=self.status.candidates,
                recorded=self.status.recorded,
                performance=self.status.performance,
                preview=self.status.preview,
                replaying=False,
            )
        except Exception as exc:  # noqa: BLE001 - report replay errors cleanly in UI
            self.status = Status(f"Dừng phát lại · {exc}")
        finally:
            self.stop.set()
            if detector:
                detector.close()

    def recover(self, camera, rect, focus, prefs, safety, moves):
        """Short reverse, then camera yaw. Abort if the safety margin shrinks."""
        start = time.monotonic()
        opposite = {"w": "s", "s": "w", "a": "d", "d": "a"}
        back = Action(frozenset(opposite[k] for k in moves))
        reverse = prefs.reverse_ms / 1000
        try:
            while not self.stop.is_set():
                stamp = time.monotonic()
                if not focus():
                    return False
                decision = safety.check(
                    np.asarray(self.desktop.grab(camera, rect)), stamp, False
                )
                if not decision.allowed or decision.clearance < 2:
                    self.status = Status(
                        "Gỡ kẹt bị chặn", decision.state, decision.reason
                    )
                    return False
                t = time.monotonic() - start
                if t >= reverse + 0.2:
                    return True
                yaw = 50 if safety.attempts % 2 else -50
                action = back if t < reverse else Action(mouse=(yaw, 0))
                self.executor.apply(
                    filtered(action, FULL, prefs, decision), decision, stamp
                )
                self.stop.wait(0.04)
            return False
        finally:
            self.executor.release()
