import ctypes
import os
import threading
import time
from ctypes import wintypes

import mss
import win32gui as win
from PIL import Image
from pynput import keyboard, mouse
from win32process import GetWindowThreadProcessId

from config.settings import HOTKEYS, KEYS
from overlay.live import GameOverlay  # noqa: F401 - desktop capability used by AgentRunner


def windows():
    result = {}

    def collect(hwnd, _):
        if win.IsWindowVisible(hwnd):
            title = win.GetWindowText(hwnd).strip()
            pid = GetWindowThreadProcessId(hwnd)[1]
            if title and title != "MewPTPL" and pid != os.getpid():
                result[(hwnd, pid)] = title
        return True

    win.EnumWindows(collect, None)
    return result


def focus(target):
    hwnd, pid = target
    if not win.IsWindow(hwnd) or GetWindowThreadProcessId(hwnd)[1] != pid:
        raise RuntimeError("Cửa sổ đã đóng. Hãy làm mới danh sách.")
    return win.GetForegroundWindow() == hwnd and not win.IsIconic(hwnd)


def rect(target):
    hwnd = target[0]
    _, _, w, h = win.GetClientRect(hwnd)
    x, y = win.ClientToScreen(hwnd, (0, 0))
    return {"left": x, "top": y, "width": w, "height": h}


capture = mss.mss


def key_down(vk):
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


RECORD_CODES = {
    "shift": 16,
    "ctrl": 17,
    "space": 32,
    "tab": 9,
    "mouse_left": 1,
    "mouse_right": 2,
    **{k: ord(k.upper()) for k in KEYS if len(k) == 1},
}


def input_state():
    """Only sampled while recording the selected foreground window."""
    return {k for k, vk in RECORD_CODES.items() if key_down(vk)}, win.GetCursorPos()


def grab(camera, box):
    shot = camera.grab(box)
    return Image.frombytes("RGB", shot.size, shot.rgb)


class Hooks:
    def __init__(self, rec):
        self.rec = rec
        self.hotkeys = HOTKEYS
        self.pressed = set()
        self.closed = threading.Event()
        self.guard = None
        self.listeners = [
            keyboard.Listener(
                on_press=lambda k: self.key(k, True),
                on_release=lambda k: self.key(k, False),
            ),
            mouse.Listener(
                on_move=lambda x, y: self.send(pos=(x, y)), on_click=self.click
            ),
        ]

    def send(self, **kwargs):
        try:
            self.rec.input(**kwargs)
        except Exception as exc:  # noqa: BLE001 - surface platform errors from worker callbacks
            self.rec.command("stop")
            self.rec.error = str(exc)

    def key(self, k, down):
        name = getattr(k, "name", "")
        bindings = self.hotkeys
        if not down:
            self.pressed.discard(name)
        if name in bindings:
            if down and name not in self.pressed:
                self.pressed.add(name)
                self.rec.command(bindings[name])
            return
        vk = getattr(k, "vk", None)
        if vk and 48 <= vk <= 90:
            name = chr(vk).lower()
        name = name.removesuffix("_l").removesuffix("_r")
        if name in KEYS:
            self.send(key=name, down=down)

    def click(self, x, y, button, down):
        if button in (mouse.Button.left, mouse.Button.right):
            self.send(key="mouse_" + button.name, down=down, pos=(x, y))

    def start(self):
        # Keep the emergency stop independent of pynput listener delivery.
        self.guard = threading.Thread(target=self.watch_stop, daemon=True)
        self.guard.start()
        for listener in self.listeners:
            listener.start()
            listener.wait()

    def watch_stop(self):
        pressed = False
        while not self.closed.wait(0.02):
            down = key_down(0x79)  # VK_F10
            if down and not pressed:
                self.rec.command("stop")
            pressed = down

    def close(self):
        self.closed.set()
        if self.guard:
            self.guard.join(1)
        for listener in self.listeners:
            listener.stop()
        self.rec.command("stop")


class WindowsInput:
    """OS-level SendInput only. No handles to the game's process."""

    cursor_target = None

    def __init__(self, target):
        self.target = target
        self.api = ctypes.WinDLL("user32", use_last_error=True)
        self.api.SendInput.argtypes = (
            wintypes.UINT,
            ctypes.POINTER(Input),
            ctypes.c_int,
        )
        self.api.SendInput.restype = wintypes.UINT

    @staticmethod
    def vk(key):
        if len(key) == 1 and key.isascii() and key.isalnum():
            return ord(key.upper())
        return {"space": 32, "tab": 9, "mouse_left": 1, "mouse_right": 2}[key]

    def down(self, key):
        return bool(self.api.GetAsyncKeyState(self.vk(key)) & 0x8000)

    def send(self, event):
        if self.api.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
            raise OSError(f"SendInput bị từ chối ({ctypes.get_last_error()})")

    def key(self, key, down):
        if down and any(
            self.api.GetAsyncKeyState(vk) & 0x8000 for vk in (0x11, 0x12, 0x5B, 0x5C)
        ):
            raise OSError("Đang giữ Ctrl, Alt hoặc Windows")
        event = Input()
        if key in ("mouse_left", "mouse_right"):
            if down:
                x, y = win.GetCursorPos()
                if self.cursor_target is not None:
                    # A map capture separates positioning from mouse-down.
                    self.check_cursor((x, y))
                box = rect(self.target)
                if not (
                    box["left"] <= x < box["left"] + box["width"]
                    and box["top"] <= y < box["top"] + box["height"]
                    and win.GetAncestor(win.WindowFromPoint((x, y)), 2)
                    == self.target[0]
                ):
                    raise OSError("Con trỏ ngoài game")
            event.mi.flags = (
                (2 if down else 4) if key == "mouse_left" else (8 if down else 16)
            )
        else:
            event.type = 1
            event.ki.vk = self.vk(key)
            event.ki.flags = 0 if down else 2
        self.send(event)

    def move(self, dx, dy):
        event = Input()
        event.mi.dx, event.mi.dy, event.mi.flags = dx, dy, 1
        self.send(event)

    def check_cursor(self, pos):
        x, y = self.cursor_target
        dx, dy = pos[0] - x, pos[1] - y
        if not focus(self.target):
            raise OSError("Game mất tiêu điểm khi đặt chuột.")
        if max(abs(dx), abs(dy)) > 3:
            raise OSError(
                f"Đã nhận bản đồ M. Con trỏ lệch ({dx}, {dy}) px so với điểm kéo. "
                "Để yên chuột, thử chế độ cửa sổ hoặc ghép từ ảnh đã lưu."
            )
        if win.GetAncestor(win.WindowFromPoint(pos), 2) != self.target[0]:
            raise OSError("Con trỏ bị che hoặc nằm ngoài game.")

    def cursor(self, x, y):
        if not focus(self.target):
            raise OSError("Cửa sổ game mất tiêu điểm trước khi kéo.")
        if win.GetAncestor(win.WindowFromPoint((x, y)), 2) != self.target[0]:
            raise OSError("Điểm kéo bị che hoặc nằm ngoài game.")
        ctypes.set_last_error(0)
        if not self.api.SetCursorPos(x, y):
            raise OSError(
                f"Windows từ chối đặt con trỏ (mã {ctypes.get_last_error()})."
            )
        self.cursor_target = (x, y)
        # Wait briefly for delayed cursor samples without repeating the drag.
        pos = win.GetCursorPos()
        for _ in range(3):
            if max(abs(pos[0] - x), abs(pos[1] - y)) <= 3:
                break
            time.sleep(0.006)
            pos = win.GetCursorPos()
        self.check_cursor(pos)


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("data", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("extra", ctypes.c_size_t),
    ]


class KeyInput(ctypes.Structure):
    _fields_ = [
        ("vk", wintypes.WORD),
        ("scan", wintypes.WORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("extra", ctypes.c_size_t),
    ]


class Payload(ctypes.Union):
    _fields_ = [("mi", MouseInput), ("ki", KeyInput)]


class Input(ctypes.Structure):
    _anonymous_ = ("payload",)
    _fields_ = [("type", wintypes.DWORD), ("payload", Payload)]
