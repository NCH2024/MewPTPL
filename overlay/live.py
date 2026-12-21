"""Display the latest Dry-Run result while the selected client is in front."""

import threading
import time

import win32gui as win
from PIL import Image

from overlay.native import Window
from overlay.render import Placement, draw

MAX_AGE = 0.30
PROBE = (41, 239, 189)


class GameOverlay:
    def __init__(self, desktop, rect, focused, stop):
        self.desktop = desktop
        self.rect = rect
        self.focused = focused
        self.stop = stop
        self.closed = threading.Event()
        self.ready = threading.Event()
        self.clean = threading.Event()
        self.frame = None
        self.failure = ""
        self.worker = threading.Thread(target=self.run, name="MewOverlay", daemon=True)

    def check(self):
        if self.failure:
            raise RuntimeError(self.failure)

    def start(self, camera):
        self.worker.start()
        if not self.ready.wait(2):
            raise RuntimeError("Lớp nổi không khởi động kịp.")
        self.check()
        if self.stop.wait(0.09) or not self.focused() or not self.worker.is_alive():
            raise RuntimeError("Dừng kiểm tra lớp nổi.")
        # A small opaque test swatch must be absent from the actual MSS path.
        region = dict(self.rect, width=20, height=12)
        sample = self.desktop.grab(camera, region)
        if (
            sum(
                max(abs(v - c) for v, c in zip(pixel, PROBE)) < 20
                for pixel in sample.getdata()
            )
            > 100
        ):
            raise RuntimeError("Ảnh chụp chứa lớp nổi. Tắt lớp nổi và xem trong Home.")
        self.clean.set()

    def close(self):
        self.closed.set()
        self.clean.set()
        if self.worker.ident is not None:
            self.worker.join(1)

    def run(self):
        window = None
        try:
            rect = self.rect
            pos = (rect["left"], rect["top"])
            size = (rect["width"], rect["height"])
            window = Window()
            window.exclude()
            if self.stop.is_set():
                return
            if not self.focused():
                raise RuntimeError("Game mất tiêu điểm trước khi mở lớp nổi.")
            window.draw(Image.new("RGB", (20, 12), PROBE), pos)
            self.ready.set()
            self.clean.wait(2)
            window.hide()
            placement = Placement()
            shown = None
            last_popup = None
            while not self.closed.wait(0.016) and not self.stop.is_set():
                win.PumpWaitingMessages()
                frame = self.frame
                now = time.monotonic()
                if not self.focused():
                    raise RuntimeError("Game mất tiêu điểm hoặc đổi kích thước.")
                if frame is None or now - frame.timestamp > MAX_AGE:
                    if shown is not None:
                        window.hide()
                        shown = None
                    continue
                x, y = win.GetCursorPos()
                popup = placement.choose(
                    size, (x - pos[0], y - pos[1]), frame.boxes, now
                )
                if frame is not shown or popup != last_popup:
                    image = draw(frame, size, popup)
                    if self.closed.is_set() or self.stop.is_set():
                        break
                    if not self.focused():
                        raise RuntimeError("Game mất tiêu điểm hoặc đổi kích thước.")
                    if time.monotonic() - frame.timestamp > MAX_AGE:
                        window.hide()
                        shown = None
                        continue
                    window.draw(image, pos)
                    shown, last_popup = frame, popup
        except Exception as exc:  # noqa: BLE001 - report native drawing failures in Home
            self.failure = f"Lỗi lớp nổi · {exc}"
        finally:
            self.ready.set()
            if window:
                window.close()
