import asyncio

import flet as ft

from recorder.data import SESSION_TYPES
from ui.components import RED, button, card, choice, label, note, section


class Record:
    def __init__(self, app):
        self.app = app
        self.choices = {}
        self.target = choice("Cửa sổ game", [])
        self.target.expand = True
        self.fps = choice(
            "Tốc độ ghi",
            [(str(i), f"{i} FPS") for i in range(5, 11)],
            str(app.prefs.fps),
        )
        self.target.on_change = self.fps.on_change = self.configure
        self.purpose = choice("Loại phiên ghi", list(SESSION_TYPES.items()), "normal")
        self.purpose.on_change = self.configure
        self.refresh = ft.IconButton(
            ft.Icons.REFRESH, tooltip="Tìm cửa sổ", on_click=self.scan
        )
        self.status = label("")
        self.numbers = note()
        self.keys = note()
        self.inputs = note()
        self.warning = ft.Text(color=RED, size=13, visible=False)
        self.hint = note()
        self.record = button("Ghi", self.command, ft.Icons.FIBER_MANUAL_RECORD)
        self.pause = button("Tạm nghỉ", self.command, ft.Icons.PAUSE, False)
        self.record.data = "toggle"
        self.pause.data = "pause"

    async def scan(self, e=None):
        found = await asyncio.to_thread(self.app.desktop.windows)
        if self.app.runtime.busy:
            return
        self.choices = {str(k): k for k in found}
        self.target.options = [
            ft.dropdown.Option(k, found[t][:40]) for k, t in self.choices.items()
        ]
        if self.target.value not in self.choices:
            self.target.value = None
        await self.configure(e)

    async def configure(self, e):
        rt = self.app.runtime
        if (
            e is not None
            and e.control is self.purpose
            and self.purpose.value in {"trees", "flowers", "holdout"}
        ):
            self.fps.value = "10"
        fps = int(self.fps.value)
        if rt.busy or not rt.rec.configure(
            self.choices.get(self.target.value), fps, self.purpose.value
        ):
            self.target.value = next(
                (k for k, v in self.choices.items() if v == rt.rec.target), None
            )
            self.fps.value = str(rt.rec.fps)
            self.purpose.value = rt.rec.purpose
        elif self.app.prefs.fps != fps:
            self.app.prefs.fps = fps
            await self.app.save()
        self.app.sync()

    async def command(self, e):
        self.app.runtime.command(e.control.data)
        self.app.sync()

    def sync(self):
        rt = self.app.runtime
        state, _, n, size, held, active, paused = rt.rec.view()
        self.status.value = state
        self.numbers.value = f"{n:,} ảnh    •    {size / 1048576:.2f} MiB"
        self.keys.value = "Đang giữ     " + (" + ".join(held).upper() or "—")
        keys, mouse, delta, recovered = rt.rec.diagnostics()
        self.inputs.value = (
            f"Ảnh có phím / nút chuột: {keys:,}   •   Rê: {mouse:,}\n"
            f"Δ chuột {delta}   •   Bổ sung: {recovered}"
        )
        self.warning.visible = (
            rt.rec.missing_after_10s
            or not keys
            and (n >= 5 * rt.rec.fps or (n > 0 and not active))
        )
        self.warning.value = (
            "Chưa ghi được phím hoặc nút chuột. Thử giữ W trong game rồi kiểm tra lại. "
            "Phiên trống sẽ bị bỏ qua khi học."
        )
        if rt.rec.missing_after_10s:
            self.warning.value = "10 giây đầu chưa có phím hoặc nút chuột. " + (
                "Đã có tín hiệu sau đó. Kiểm tra lại đoạn đầu."
                if keys
                else "Thử giữ W và kiểm tra bộ đếm trước khi ghi tiếp."
            )
        self.target.disabled = self.refresh.disabled = self.fps.disabled = rt.busy
        self.purpose.disabled = rt.busy
        self.record.disabled = (rt.busy and not active) or self.app.preview
        self.pause.disabled = not active
        a, b = ("F7", "F6") if self.app.prefs.alternate else ("F9", "F8")
        self.record.text = ("Dừng ghi" if active else "Bắt đầu ghi") + f"   ·   {a}"
        self.pause.text = ("Tiếp tục" if paused else "Tạm nghỉ") + f"   ·   {b}"
        self.hint.value = (
            f"Chọn game rồi chuyển sang cửa sổ đó. Nhấn {a} để ghi và F10 để dừng ngay."
        )
        if self.purpose.value in {"trees", "flowers", "holdout"}:
            self.hint.value += "\nGhi 4–6 phút ở 10 FPS. Điền kết quả vào NHAT_KY_PHIEN.csv sau khi dừng."
            if self.purpose.value == "holdout":
                self.hint.value += " Phiên này được khóa và loại khỏi tập học."

    def controls(self):
        return [
            card(ft.Row([self.target, self.refresh]), self.fps, self.purpose),
            card(
                section("Phiên ghi", ft.Icons.FIBER_MANUAL_RECORD, "#EF6776"),
                self.status,
                self.numbers,
                self.keys,
                self.inputs,
                self.warning,
            ),
            self.hint,
            self.record,
            self.pause,
        ]
