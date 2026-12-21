import flet as ft

from controller.input_executor import DRY, MODES, SEMI
from ui.components import RED, button, card, choice, label, note, section


class Home:
    def __init__(self, app):
        self.app = app
        self.mode = choice("Chế độ", [(k, k) for k in MODES], DRY)
        self.mode.on_change = self.change
        self.message = label("")
        self.safety = ft.Text(size=14, weight="bold")
        self.prediction = ft.Text(size=14)
        self.sent = ft.Text(size=14)
        self.note = note()
        self.details = note()
        self.objects = note()
        self.minimized_for_game = False
        self.overlay = ft.Switch(
            label="Popup dự đoán trên game",
            value=app.prefs.overlay,
            on_change=self.change_overlay,
        )
        self.boxes = ft.Switch(
            label="Khung và nhãn đối tượng",
            value=app.prefs.overlay_boxes,
            on_change=self.change_overlay,
        )
        self.hint = note(
            "Dry-Run sẽ thu nhỏ app. Chuyển về game trong 15 giây. F10 dừng và mở lại app."
        )
        self.start = button("Bắt đầu", self.launch, ft.Icons.PLAY_ARROW_ROUNDED)
        self.kill = button(
            "Dừng khẩn cấp   ·   F10", app.stop, ft.Icons.STOP_CIRCLE_OUTLINED, False
        )
        self.kill.style = ft.ButtonStyle(color=RED)
        self.sync()

    async def change(self, e):
        self.app.sync()

    async def change_overlay(self, e):
        self.app.prefs.overlay = self.overlay.value
        self.app.prefs.overlay_boxes = self.boxes.value
        self.app.sync()
        await self.app.save()

    async def launch(self, e):
        if self.app.runtime.agent.active:
            await self.app.stop(e)
            return
        app = self.app
        if not app.model.selected() or not app.runtime.rec.target:
            app.nav.selected_index = 3 if not app.model.selected() else 1
            await app.render()
            return
        if app.preview:
            return
        try:
            app.runtime.error = ""
            app.runtime.start(
                app.model.selected(), self.mode.value, app.prefs, app.model.gpu.value
            )
            if (
                self.mode.value == DRY
                and app.prefs.overlay
                and app.runtime.agent.active
                and hasattr(app.desktop, "GameOverlay")
            ):
                self.minimized_for_game = True
                app.page.window.always_on_top = False
                app.page.window.minimized = True
        except (ValueError, OSError) as err:
            app.runtime.error = str(err)
        app.sync()

    def sync(self):
        rt = self.app.runtime
        status = rt.agent.status
        busy = rt.agent.active
        if self.minimized_for_game and not busy:
            self.minimized_for_game = False
            self.app.page.window.minimized = False
            self.app.page.window.always_on_top = self.app.prefs.pin
        planet = self.app.prefs.layout == "planet"
        pilot = self.app.model.pilot
        if planet or pilot:
            self.mode.value = DRY
        self.mode.disabled = rt.busy or planet or pilot
        self.overlay.disabled = rt.busy or self.mode.value != DRY
        self.boxes.disabled = self.overlay.disabled or not self.overlay.value
        self.hint.visible = self.mode.value == DRY and self.overlay.value
        self.objects.value = status.objects
        self.objects.visible = bool(status.objects)
        self.start.disabled = rt.busy and not busy
        self.start.text = (
            "Dừng bot"
            if busy
            else ("Chọn mô hình" if not self.app.model.selected() else "Bắt đầu")
        )
        self.start.icon = ft.Icons.STOP_ROUNDED if busy else ft.Icons.PLAY_ARROW_ROUNDED
        self.message.value = (
            status.message
            if busy or status.message != "Sẵn sàng"
            else "Sẵn sàng"
            if self.app.model.selected()
            else "Chưa chọn mô hình"
        )
        if rt.rec.view()[5]:
            self.message.value = rt.rec.status
        self.safety.value = f"{status.safety}  ·  {status.reason}"
        self.safety.color = {
            "SAFE": "#2BAD80",
            "UNKNOWN": ft.Colors.ON_SURFACE_VARIANT,
        }.get(status.safety, RED)
        self.prediction.value = f"AI dự đoán     {status.prediction}"
        self.sent.value = f"Sau bộ lọc     {status.output}"
        self.details.value = (
            f"{status.fps:.1f} FPS   •   {status.ms:.0f} ms   {status.icon}"
            if busy
            else "Chọn game ở Ghi và mô hình ở Model."
        )
        self.note.value = {
            DRY: "Chỉ xem dự đoán. Không gửi phím hoặc chuột.",
            SEMI: "Bạn điều hướng. Bot chỉ tương tác và đổi công cụ.",
            MODES[2]: "Bot điều hướng và tương tác. Kiểm tra Dry-Run trước khi bật.",
        }[self.mode.value]
        if pilot:
            self.note.value = (
                "Mô hình thử nghiệm · Chỉ xem dự đoán. Không gửi phím hoặc chuột."
            )
        elif planet:
            self.note.value = (
                "Bản đồ M · chỉ Dry-Run. Không gửi lệnh khi chưa định vị liên tục."
            )

    def controls(self):
        return [
            card(
                section("Trạng thái", ft.Icons.INSIGHTS, ft.Colors.PRIMARY),
                self.message,
                self.details,
                self.objects,
                self.prediction,
                self.sent,
                ft.Divider(height=1),
                self.safety,
            ),
            card(self.mode, self.note, self.overlay, self.boxes, self.hint),
            self.start,
            self.kill,
        ]
