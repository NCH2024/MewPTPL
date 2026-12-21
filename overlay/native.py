"""Windows-only, click-through layered window owned by the rendering thread."""

import ctypes
from ctypes import wintypes

import win32con as c
import win32gui as win
from PIL import ImageWin

EXCLUDE_FROM_CAPTURE = 0x11


class Window:
    def __init__(self):
        style = (
            c.WS_EX_LAYERED
            | c.WS_EX_TRANSPARENT
            | c.WS_EX_NOACTIVATE
            | c.WS_EX_TOOLWINDOW
            | c.WS_EX_TOPMOST
        )
        self.hwnd = win.CreateWindowEx(
            style, "Static", "", c.WS_POPUP | c.WS_DISABLED, 0, 0, 1, 1, 0, 0, 0, None
        )

    def exclude(self):
        user = ctypes.WinDLL("user32", use_last_error=True)
        set_affinity = user.SetWindowDisplayAffinity
        set_affinity.argtypes = (wintypes.HWND, wintypes.DWORD)
        get_affinity = user.GetWindowDisplayAffinity
        get_affinity.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
        flag = wintypes.DWORD()
        if not (
            set_affinity(self.hwnd, EXCLUDE_FROM_CAPTURE)
            and get_affinity(self.hwnd, ctypes.byref(flag))
            and flag.value == EXCLUDE_FROM_CAPTURE
        ):
            raise OSError("Windows không hỗ trợ tách lớp nổi khỏi ảnh chụp.")

    def draw(self, image, position):
        screen = win.GetDC(0)
        try:
            dc = win.CreateCompatibleDC(screen)
            try:
                bitmap = win.CreateCompatibleBitmap(screen, *image.size)
                old = win.SelectObject(dc, bitmap)
                try:
                    ImageWin.Dib(image).draw(dc, (0, 0, *image.size))
                    win.UpdateLayeredWindow(
                        self.hwnd,
                        screen,
                        position,
                        image.size,
                        dc,
                        (0, 0),
                        0,
                        None,
                        c.ULW_COLORKEY,
                    )
                finally:
                    win.SelectObject(dc, old)
                    win.DeleteObject(bitmap)
            finally:
                win.DeleteDC(dc)
        finally:
            win.ReleaseDC(0, screen)
        win.ShowWindow(self.hwnd, c.SW_SHOWNOACTIVATE)
        win.PumpWaitingMessages()

    def hide(self):
        win.ShowWindow(self.hwnd, c.SW_HIDE)

    def close(self):
        win.DestroyWindow(self.hwnd)
