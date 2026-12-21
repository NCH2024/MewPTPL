import threading
import time
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from ai.dataset import LENGTH
from ai.inference import Action, Inference
from config.preferences import MOVES
from controller.input_executor import DRY, FULL, MODES, SEMI, InputExecutor, filtered
from overlay.detection import Detector
from overlay.render import Frame, prediction_line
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
                        detector = Detector()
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
                    previous = Action()
                    continue
                return
            prediction = policy.predict(rgb, previous, prefs.icon_roi)
            seen += 1
            boxes = detector.detect(rgb) if detector else ()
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
            fps = 0 if last is None else 1 / max(0.001, tick - last)
            objects = ""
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
                )
                if detector:
                    objects = " · ".join(f"{b.label} {b.score:.2f}" for b in boxes) or (
                        "Chưa khớp đối tượng"
                        if detector.regions or detector.patterns or detector.names
                        else "Chưa có mẫu trong data/overlay"
                    )
                    if detector.regions:
                        objects = "ONNX vùng · " + objects
            self.status = Status(
                f"{mode} · {policy.provider.replace('ExecutionProvider', '')}",
                decision.state,
                decision.reason,
                prediction.describe(),
                command.describe(),
                fps,
                elapsed * 1000,
                policy.icon,
                objects,
            )
            last = tick
            previous = prediction if mode == DRY else command
            self.stop.wait(max(0, 1 / policy.fps - elapsed))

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
