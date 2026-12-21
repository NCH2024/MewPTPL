import asyncio
from copy import deepcopy

import flet as ft

from config.preferences import Preferences
from config.settings import HOTKEYS
from controller.runtime import Runtime
from ui.components import RED, header
from ui.home import Home
from ui.model import Model
from ui.record import Record
from ui.zones import Zones

TITLES = [
    ("Tổng quan", "Điều khiển và theo dõi trực tiếp"),
    ("Ghi dữ liệu", "Lưu hình ảnh và thao tác theo phiên"),
    ("Vùng cấm", "Hiệu chỉnh bản đồ và vùng bảo tồn"),
    ("Mô hình", "Học từ những phiên chơi của bạn"),
]


class App:
    def __init__(self, page, desktop, prefs, preview):
        self.page, self.desktop, self.prefs, self.preview = (
            page,
            desktop,
            prefs,
            preview,
        )
        self.runtime = Runtime(desktop)
        self.hooks = desktop.Hooks(self.runtime)
        self.closed = False
        self.saving = asyncio.Lock()
        self.model = Model(self)
        self.home = Home(self)
        self.record = Record(self)
        self.zones = Zones(self)
        self.tabs = [self.home, self.record, self.zones, self.model]
        self.error = ft.Text(color=RED, visible=False)
        self.body = ft.Column(expand=True, scroll=ft.ScrollMode.AUTO, spacing=14)
        self.nav = ft.NavigationBar(
            selected_index=0,
            on_change=self.render,
            elevation=0,
            destinations=[
                ft.NavigationBarDestination(icon=icon, label=name)
                for icon, name in [
                    (ft.Icons.HOME_ROUNDED, "Home"),
                    (ft.Icons.FIBER_MANUAL_RECORD, "Ghi"),
                    (ft.Icons.SHIELD_OUTLINED, "Vùng cấm"),
                    (ft.Icons.TUNE, "Model"),
                ]
            ],
        )

    async def save(self):
        if self.preview:
            return
        async with self.saving:
            try:
                await asyncio.to_thread(deepcopy(self.prefs).save)
                self.runtime.error = ""
            except (OSError, ValueError) as exc:
                self.runtime.error = str(exc)

    async def stop(self, e):
        self.runtime.command("stop")
        self.sync()

    def sync(self):
        if self.closed:
            return
        for tab in self.tabs:
            tab.sync()
        self.error.value = self.runtime.error or self.runtime.rec.error
        self.error.visible = bool(self.error.value)
        self.page.update()

    async def monitor(self):
        last = None
        while not self.closed:
            ended = self.runtime.poll()
            snapshot = (
                self.runtime.rec.view(),
                self.runtime.agent.status,
                self.runtime.busy,
                self.runtime.error,
                self.runtime.progress,
                self.runtime.map_progress,
            )
            if ended:
                await self.model.scan(latest=True)
            if snapshot != last or self.runtime.training:
                self.sync()
                last = snapshot
            await asyncio.sleep(0.2)

    def style(self):
        p = self.prefs
        self.hooks.hotkeys = (
            {"f7": "toggle", "f6": "pause", "f10": "stop"} if p.alternate else HOTKEYS
        )
        self.page.theme_mode = ft.ThemeMode.DARK if p.dark else ft.ThemeMode.LIGHT
        self.page.bgcolor = "#000000" if p.dark else "#F2F3F7"
        self.nav.bgcolor = "#17171A" if p.dark else "#FFFFFF"
        self.page.theme = ft.Theme(
            color_scheme=ft.ColorScheme(
                primary="#235CCA",
                surface="#FFFFFF",
                on_surface="#181920",
                on_surface_variant="#525968",
            )
        )
        self.page.dark_theme = ft.Theme(
            color_scheme=ft.ColorScheme(
                primary="#91B4FF",
                surface="#17171A",
                on_surface="#F4F4F6",
                on_surface_variant="#BDBDC7",
            )
        )
        if not self.preview:
            self.page.window.always_on_top = p.pin

    async def theme(self, e):
        self.prefs.dark = self.model.dark.value
        self.prefs.pin = self.model.pin.value
        self.prefs.alternate = self.model.alternate.value
        self.style()
        await self.save()
        self.sync()

    async def render(self, e=None):
        i = self.nav.selected_index
        self.body.controls = [header(*TITLES[i]), self.error, *self.tabs[i].controls()]
        self.sync()
        if i == 2:
            await self.zones.planet.list_sessions()
        if i == 3:
            await self.model.scan()

    async def shutdown(self, e):
        self.closed = True
        await asyncio.to_thread(self.runtime.close)
        await asyncio.to_thread(self.hooks.close)


async def build(page, desktop, preview=False):
    page.title = "MewPTPL"
    page.padding = 0
    if not preview:
        page.window.width = 380
        page.window.height = 780
    error = ""
    try:
        prefs = Preferences() if preview else await asyncio.to_thread(Preferences.load)
    except (
        ValueError,
        OSError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
    ) as exc:
        error = f"Cấu hình lỗi · {exc}"
        prefs = Preferences()
    app = App(page, desktop, prefs, preview)
    app.runtime.error = error
    page.on_disconnect = app.shutdown
    page.navigation_bar = app.nav
    app.style()
    page.add(ft.Container(app.body, padding=16, expand=True))
    await app.record.scan()
    await app.model.scan()
    await app.zones.load()
    await app.render()
    await asyncio.to_thread(app.hooks.start)
    page.run_task(app.monitor)
    return app
