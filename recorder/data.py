import csv
import json
import threading
import time
from datetime import datetime
from uuid import uuid4

from config.settings import ROOT

SESSION_TYPES = {
    "normal": "Thông thường",
    "trees": "Cây và vật rơi",
    "flowers": "Hoa, tưới và đổi công cụ",
    "detail": "Cá và bọ · ảnh tâm mỗi khung",
    "holdout": "Hỗn hợp · khóa kiểm thử",
}


def journal(folder, purpose, seconds):
    groups = {"trees": "B", "flowers": "C", "holdout": "D"}
    if purpose not in groups:
        return
    path = folder.parent / "NHAT_KY_PHIEN.csv"
    header = [
        "Nhóm",
        "Tên thư mục phiên",
        "Từ giây",
        "Đến giây",
        "Hoạt động",
        "Công cụ",
        "Dấu hiệu trước thao tác",
        "Kết quả thực tế",
        "Lỗi hoặc tình huống bỏ qua",
        "Ghi chú",
        "Mục đích",
    ]
    with path.open("a+", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        if not f.tell():
            writer.writerow(header)
        else:
            f.seek(0)
            prior = f.read()
            if next(csv.reader(prior.lstrip("\ufeff").splitlines()), None) != header:
                raise ValueError("Tiêu đề nhật ký khác mẫu, cần điền thủ công")
            if not prior.endswith(("\r", "\n")):
                f.write("\n")
        writer.writerow(
            [
                groups[purpose],
                folder.name,
                0,
                round(seconds, 2),
                SESSION_TYPES[purpose],
                "",
                "",
                "",
                "",
                "Cần ghi kết quả thật",
                "Kiểm thử độc lập" if purpose == "holdout" else "Thu mẫu",
            ]
        )


def save_detail(folder, image, row, continuous=False):
    """Keep native pixels even for a tap released between two captures."""
    if not continuous and not any(
        pressed and key in {"f", "e", "space", "mouse_left", "mouse_right", "tab"}
        for _, key, pressed in row["events"]
    ):
        return 0
    w, h = image.size
    x, y = max(0, (w - 320) // 2), max(0, (h - 240) // 2)
    rect = (x, y, min(x + 320, w), min(y + 240, h))
    path = folder / "detail" / row["image"]
    path.parent.mkdir(exist_ok=True)
    image.crop(rect).save(path, quality=95, subsampling=0)
    row["detail"] = path.relative_to(folder).as_posix()
    row["detail_rect"] = rect
    row["source_size"] = (w, h)
    return path.stat().st_size


class DataRecorder:
    def __init__(self, desktop, root=ROOT):
        self.desktop = desktop
        self.root = root
        self.lock = threading.RLock()
        self.worker = None
        self.stop = threading.Event()
        self.stop.set()
        self.target = None
        self.fps = 8
        self.purpose = "normal"
        self.paused = False
        self.count = self.size = self.total = 0
        self.status = "Sẵn sàng"
        self.error = ""
        self.key_frames = self.mouse_frames = 0
        self.last_motion = (0, 0)
        self.recovered = 0
        self.missing_after_10s = False
        self.reset_inputs()

    def reset_inputs(self):
        self.held = set()
        self.events = []
        self.pos = None
        self.dx = self.dy = 0

    def view(self):
        with self.lock:
            return (
                self.status,
                self.error,
                self.count,
                self.total,
                sorted(self.held),
                bool(self.worker and self.worker.is_alive()),
                self.paused,
            )

    def diagnostics(self):
        with self.lock:
            return self.key_frames, self.mouse_frames, self.last_motion, self.recovered

    def configure(self, target, fps, purpose="normal"):
        with self.lock:
            if self.worker and self.worker.is_alive():
                return False
            if not 5 <= fps <= 10:
                raise ValueError("FPS")
            if purpose not in SESSION_TYPES:
                raise ValueError("Loại phiên không hợp lệ")
            self.purpose = purpose
            self.target, self.fps = target, fps
            return True

    def command(self, action):
        with self.lock:
            running = not self.stop.is_set()
            if action == "stop" or (action == "toggle" and running):
                self.stop.set()
                self.reset_inputs()
                self.paused = False
                self.status = "Đã dừng"
            elif action == "pause" and running:
                self.paused = not self.paused
                self.reset_inputs()
                self.status = "Tạm nghỉ" if self.paused else "Đang chờ"
            elif action == "toggle":
                if self.worker and self.worker.is_alive():
                    return
                if not self.target:
                    self.error = "Hãy chọn cửa sổ game trong tab Ghi."
                    return
                self.error = ""
                self.count = self.size = self.total = 0
                self.key_frames = self.mouse_frames = self.recovered = 0
                self.missing_after_10s = False
                self.last_motion = (0, 0)
                self.status = "Đang mở phiên"
                self.start = time.perf_counter()
                self.stop.clear()
                self.worker = threading.Thread(target=self.run, daemon=True)
                self.worker.start()

    def elapsed(self):
        return round((time.perf_counter() - self.start) * 1000, 3)

    def input(self, key=None, down=False, pos=None):
        with self.lock:
            if self.stop.is_set() or self.paused:
                return
            if not self.desktop.focus(self.target):
                self.reset_inputs()
                return
            self.update_input(key, down, pos)

    def update_input(self, key=None, down=False, pos=None):
        if pos is not None:
            if self.pos is not None:
                self.dx += pos[0] - self.pos[0]
                self.dy += pos[1] - self.pos[1]
            self.pos = pos
        if key and (key in self.held) != down:
            (self.held.add if down else self.held.remove)(key)
            self.events.append([self.elapsed(), key, down])

    def reconcile(self):
        """Fill missed transitions without repeating events already seen by hooks."""
        with self.lock:
            if self.paused or self.stop.is_set():
                return
            if not self.desktop.focus(self.target):
                self.reset_inputs()
                return
            keys, pos = self.desktop.input_state()
            if not self.desktop.focus(self.target):
                self.reset_inputs()
                return
            for key in sorted(keys ^ self.held):
                self.update_input(key, key in keys)
                self.recovered += 1
            self.update_input(pos=pos)

    def poll_inputs(self):
        try:
            while not self.stop.wait(0.015):
                self.reconcile()
        except Exception as exc:  # noqa: BLE001 - stop the worker on a platform failure
            self.error = f"Lỗi đọc thao tác · {exc}"
            self.command("stop")

    def sample(self):
        with self.lock:
            if self.stop.is_set() or self.paused:
                return None
            if not self.desktop.focus(self.target):
                self.reset_inputs()
                self.status = "Chờ game ở phía trước"
                return None
            row = {
                "t_ms": self.elapsed(),
                "keys": sorted(self.held),
                "mouse": [self.dx, self.dy],
                "events": self.events,
                "fps": self.fps,
            }
            self.events = []
            self.dx = self.dy = 0
            return row

    def run(self):
        poller = None
        try:
            if hasattr(self.desktop, "input_state"):
                poller = threading.Thread(target=self.poll_inputs, daemon=True)
                poller.start()
            folder = self.root / (
                datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8]
            )
            folder.mkdir(parents=True)
            if self.purpose == "holdout":
                shelf = self.root / "holdout"
                shelf.mkdir(exist_ok=True)
                # Fail closed before creating a log that could be discovered by training.
                (shelf / (folder.name + ".txt")).write_text(
                    "Kiểm thử hỗn hợp, không học hay chọn ngưỡng.", encoding="utf8"
                )
            (folder / "session.json").write_text(
                json.dumps(
                    {
                        "purpose": self.purpose,
                        "fps": self.fps,
                        "label": SESSION_TYPES[self.purpose],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf8",
            )
            with (
                self.desktop.capture() as camera,
                (folder / "actions.jsonl").open("xb") as log,
            ):
                deadline = time.perf_counter()
                recorded_ms = 0.0
                row_end_ms = 0
                last = None
                while not self.stop.is_set():
                    tick = time.perf_counter()
                    row = self.sample()
                    if row is not None:
                        rect = self.desktop.rect(self.target)
                        row["t_grab_start_ms"] = self.elapsed()
                        image = self.desktop.grab(camera, rect)
                        row["t_grab_ms"] = self.elapsed()
                        if (
                            not self.stop.is_set()
                            and not self.paused
                            and self.desktop.focus(self.target)
                            and rect == self.desktop.rect(self.target)
                        ):
                            row["image"] = f"{self.count:07}.jpg"
                            extra = save_detail(
                                folder, image, row, self.purpose == "detail"
                            )
                            image.thumbnail((960, 540))
                            if last is not None:
                                recorded_ms += min(
                                    row["t_grab_ms"] - last, 2000 / self.fps
                                )
                            last = row["t_grab_ms"]
                            path = folder / row["image"]
                            image.save(path, quality=82)
                            log.write(
                                (json.dumps(row, separators=(",", ":")) + "\n").encode()
                            )
                            log.flush()
                            row_end_ms = row["t_grab_ms"]
                            with self.lock:
                                self.count += 1
                                if row["keys"] or row["events"]:
                                    self.key_frames += 1
                                if recorded_ms >= 10000 and not self.key_frames:
                                    self.missing_after_10s = True
                                if any(row["mouse"]):
                                    self.mouse_frames += 1
                                    self.last_motion = tuple(row["mouse"])
                                self.size += path.stat().st_size + extra
                                self.total = self.size + log.tell()
                                if not self.paused and not self.stop.is_set():
                                    self.status = "Đang ghi"
                    else:
                        last = None
                    # Account for the Windows timer overshoot without catch-up bursts.
                    deadline = max(deadline + 1 / self.fps, tick + 0.75 / self.fps)
                    self.stop.wait(max(0, deadline - time.perf_counter()))
            if self.count:
                journal(folder, self.purpose, row_end_ms / 1000)
        except Exception as exc:  # noqa: BLE001 - surface platform errors from worker callbacks
            with self.lock:
                self.command("stop")
                self.error = str(exc) or type(exc).__name__
        finally:
            self.stop.set()
            if poller:
                poller.join()
