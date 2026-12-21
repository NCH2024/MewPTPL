import ctypes
import sys

if __name__ == "__main__":
    if sys.platform != "win32":
        sys.exit("MewPTPL cần Windows 10/11.")
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    import flet as ft

    from controller import windows
    from ui.app import build

    async def main(page):
        await build(page, windows)

    ft.app(target=main)
