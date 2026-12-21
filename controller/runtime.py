"""Serialize UI and global hotkey commands without waiting on capture or training."""

import multiprocessing
import queue
import threading
import time

from ai.trainer import worker
from controller.agent_runner import AgentRunner
from recorder.data import DataRecorder


class Runtime:
    def __init__(self, desktop):
        self.desktop = desktop
        self.rec = DataRecorder(desktop)
        self.agent = AgentRunner(desktop)
        self.lock = threading.RLock()
        self.process = None
        self.progress = ""
        self.error = ""
        self.calibrating = False
        self.mapping = False
        self.cancel_map = threading.Event()
        self.map_progress = ""
        self.cancel_capture = threading.Event()
        self.closed = False

    @property
    def training(self):
        return self.process is not None and self.process.is_alive()

    @property
    def busy(self):
        return (
            self.agent.active
            or self.rec.view()[5]
            or self.training
            or self.calibrating
            or self.mapping
        )

    def input(self, **kwargs):
        self.rec.input(**kwargs)

    def command(self, action):
        with self.lock:
            if action == "stop":
                self.agent.halt()
                self.cancel_capture.set()
                self.cancel_map.set()
                self.rec.command("stop")
                if self.training:
                    self.cancel.set()
                    self.progress = "Đang hủy…"
            elif not (
                self.closed
                or self.agent.active
                or self.training
                or self.calibrating
                or self.mapping
            ):
                self.error = ""
                self.rec.command(action)

    def start(self, *args):
        with self.lock:
            if not self.busy and not self.closed:
                self.agent.start(self.rec.target, *args)

    def replay(self, session_folder, model_folder, prefs, cuda=False):
        with self.lock:
            if not self.busy and not self.closed:
                self.agent.start_replay(session_folder, model_folder, prefs, cuda)

    def train(self, folders, kind, epochs, icons, finetune):
        with self.lock:
            if self.busy or self.closed:
                return
            ctx = multiprocessing.get_context("spawn")
            self.cancel = ctx.Event()
            self.events = ctx.Queue()
            self.process = ctx.Process(
                target=worker,
                args=(folders, kind, epochs, icons, finetune, self.events, self.cancel),
                daemon=True,
            )
            self.process.start()
            self.started = time.monotonic()
            self.progress = "Đang chuẩn bị…"

    def poll(self):
        if self.process is None:
            return False
        done = not self.training
        while True:
            try:
                self.progress = self.events.get_nowait()
            except queue.Empty:
                break
        if done:
            self.process.join()
            if self.process.exitcode:
                self.progress = f"Tiến trình dừng ({self.process.exitcode})"
            self.events.close()
            self.process = None
        return done

    def snapshot(self):
        with self.lock:
            target = self.rec.target
            if not target or self.busy or self.closed:
                raise ValueError("Chọn cửa sổ trong tab Ghi và dừng các tác vụ trước.")
            self.calibrating = True
            self.cancel_capture.clear()
        try:
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline:
                if self.cancel_capture.wait(0.1):
                    raise RuntimeError("Đã hủy chụp")
                if self.desktop.focus(target):
                    if self.cancel_capture.wait(0.4) or not self.desktop.focus(target):
                        continue
                    rect = self.desktop.rect(target)
                    with self.desktop.capture() as camera:
                        shot = self.desktop.grab(camera, rect)
                    if (
                        self.desktop.focus(target)
                        and rect == self.desktop.rect(target)
                        and not self.cancel_capture.is_set()
                    ):
                        return shot
            raise TimeoutError("Chưa thấy cửa sổ game ở phía trước")
        finally:
            self.calibrating = False

    def close(self):
        self.closed = True
        self.command("stop")
        if self.rec.worker:
            self.rec.worker.join(2)
        if self.agent.thread:
            self.agent.thread.join(1)
        if self.process:
            self.process.join(2)
            if self.process.is_alive():
                self.process.terminate()
