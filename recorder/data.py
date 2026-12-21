import json
import threading
import time
from datetime import datetime
from uuid import uuid4

from config.settings import ROOT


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
        self.paused = False
        self.count = self.size = self.total = 0
        self.status = "Sẵn sàng"
        self.error = ""
        self.key_frames = self.mouse_frames = 0
        self.last_motion = (0, 0)
        self.recovered = 0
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

    def configure(self, target, fps):
        with self.lock:
            if self.worker and self.worker.is_alive():
                return False
            if not 5 <= fps <= 10:
                raise ValueError("FPS")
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
            with (
                self.desktop.capture() as camera,
                (folder / "actions.jsonl").open("xb") as log,
            ):
                while not self.stop.is_set():
                    tick = time.perf_counter()
                    row = self.sample()
                    if row is not None:
                        rect = self.desktop.rect(self.target)
                        image = self.desktop.grab(camera, rect)
                        if self.desktop.focus(
                            self.target
                        ) and rect == self.desktop.rect(self.target):
                            image.thumbnail((960, 540))
                            row["image"] = f"{self.count:07}.jpg"
                            path = folder / row["image"]
                            image.save(path, quality=82)
                            log.write(
                                (json.dumps(row, separators=(",", ":")) + "\n").encode()
                            )
                            log.flush()
                            with self.lock:
                                self.count += 1
                                if row["keys"] or row["events"]:
                                    self.key_frames += 1
                                if any(row["mouse"]):
                                    self.mouse_frames += 1
                                    self.last_motion = tuple(row["mouse"])
                                self.size += path.stat().st_size
                                self.total = self.size + log.tell()
                                if not self.paused and not self.stop.is_set():
                                    self.status = "Đang ghi"
                    self.stop.wait(max(0, 1 / self.fps - (time.perf_counter() - tick)))
        except Exception as exc:  # noqa: BLE001 - surface platform errors from worker callbacks
            with self.lock:
                self.command("stop")
                self.error = str(exc) or type(exc).__name__
        finally:
            self.stop.set()
            if poller:
                poller.join()
