"""Build a draft atlas without changing the current calibration until accepted."""

import asyncio
from copy import deepcopy

import flet as ft
import numpy as np
from PIL import Image

from config.settings import ROOT
from controller.map_scanner import SCANS, MapScanner, interrupted, read_tiles, slider
from safety.planet import normalized, scan, stitch
from ui.components import button, card, choice, note, section


class PlanetPanel:
    def __init__(self, zones, render_image, save_image):
        self.zones, self.app = zones, zones.app
        self.render_image, self.save_image = render_image, save_image
        self.sources = {}
        self.views = []
        self.draft = None
        self.partial = False
        self.zoom = choice(
            "Khi quét tự động",
            [("max", "Toàn cảnh rồi zoom tối đa"), ("keep", "Giữ zoom hiện tại")],
            "keep",
        )
        self.auto = button("Quét bản đồ tự động", self.collect, ft.Icons.PLAY_ARROW)
        self.stop = button("Hủy quét · F10", self.app.stop, ft.Icons.STOP, False)
        self.source = choice("Lần quét hoặc phiên ghi", [])
        self.import_maps = button(
            "Ghép từ ảnh đã lưu", self.collect, ft.Icons.MAP_OUTLINED, False
        )
        self.add_map = button("Thêm góc M vừa chụp", self.collect, ft.Icons.ADD, False)
        self.use_map = button("Dùng bản đồ đã ghép", self.accept, ft.Icons.CHECK)
        self.discard = ft.TextButton("Bỏ bản nháp", on_click=self.clear)
        self.preview = ft.Container(alignment=ft.alignment.center)
        self.draft_card = card(
            section("Bản đồ nháp", ft.Icons.MAP_OUTLINED, "#83A5FC"),
            self.preview,
            self.use_map,
            self.discard,
        )
        self.status = note()
        self.sample = choice("Kiểm tra góc M", [])
        self.sample.on_change = self.choose

    async def list_sessions(self):
        if self.app.preview:
            return
        paths = await asyncio.to_thread(
            lambda: sorted(
                [*SCANS.glob("*/tile_000.png"), *ROOT.glob("*/actions.jsonl")],
                key=lambda p: p.parent.name,
                reverse=True,
            )
        )
        self.sources = {
            ("Quét " if f.suffix == ".png" else "Ghi ") + f.parent.name: f.parent
            for f in paths
        }
        self.source.options = [
            ft.dropdown.Option(k, " ".join(k.split("_")[:2])) for k in self.sources
        ]
        if self.source.value not in self.sources:
            self.source.value = next(iter(self.sources), None)
        self.app.sync()

    async def collect(self, e):
        rt = self.app.runtime
        live = e.control is self.auto
        if live and self.app.preview:
            return
        with rt.lock:
            if rt.busy or rt.closed:
                return
            rt.mapping = True
            rt.cancel_map.clear()
            target = rt.rec.target

        def progress(text):
            rt.map_progress = text

        folder = None
        warning = ""
        partial = False
        rt.map_progress = "Đang tìm các góc bản đồ…"
        self.app.sync()
        try:
            if live:
                scanner = MapScanner(rt.desktop, target, rt.cancel_map, progress)
                shots = await asyncio.to_thread(scanner.run, self.zoom.value == "max")
                folder = scanner.folder
                warning = scanner.warning
            elif e.control is self.add_map:
                frame = normalized(np.asarray(self.zones.shot))
                if frame is None:
                    raise ValueError(
                        "Chưa thấy bản đồ M. Chụp lại khi M đã mở ổn định ở 16:9."
                    )
                if self.views:
                    original = slider(self.views[0])
                    current = slider(frame)
                    if (
                        original is not None
                        and current is not None
                        and abs(original - current) > 6
                    ):
                        raise ValueError(
                            "Góc mới khác mức zoom. Chỉnh lại zoom trước khi chụp."
                        )
                partial = self.partial
                shots = [*self.views, frame]
            else:
                source = self.sources.get(self.source.value)
                if source is None:
                    raise ValueError("Chọn một phiên đã lưu.")
                if source.parent == SCANS:
                    partial = await asyncio.to_thread(interrupted, source)
                    shots = await asyncio.to_thread(read_tiles, source, rt.cancel_map)
                    folder = source
                else:
                    shots = await asyncio.to_thread(
                        scan, [source], rt.cancel_map, progress
                    )
            rt.map_progress = "Đang ghép địa hình…"
            atlas = await asyncio.to_thread(stitch, shots, rt.cancel_map, progress)
            if folder is not None and not rt.cancel_map.is_set():
                await asyncio.to_thread(atlas.image.save, folder / "draft.png")
            src = await asyncio.to_thread(
                self.render_image, atlas.image, self.app.prefs, [], "preview", None
            )
            if rt.cancel_map.is_set():
                raise InterruptedError("Đã hủy quét.")
            self.draft = atlas.image
            self.preview.content = ft.InteractiveViewer(
                ft.Image(src_base64=src), max_scale=6
            )
            self.zones.resize_images()
            self.partial = partial
            self.views = shots
            self.sample.options = [
                ft.dropdown.Option(str(i), f"Góc {i + 1}") for i in range(len(shots))
            ]
            self.sample.value = None
            self.status.value = (
                (warning + " " if warning else "")
                + ("Lần quét bị ngắt. " if partial else "")
                + (
                    f"Nháp · ghép {atlas.accepted}/{atlas.total} góc. Kiểm tra đường nối trước khi lưu. "
                    "Màu xám là khu vực chưa quét. Có thể chụp thêm góc M để bù."
                )
            )
        except Exception as exc:  # noqa: BLE001 - include native Win32 and MSS capture errors
            self.status.value = str(exc) + (
                " Vẫn giữ bản nháp trước." if self.draft else ""
            )
        finally:
            rt.mapping = False
            rt.map_progress = ""
            self.app.sync()
            if live and not self.app.closed:
                if scanner.folder is not None:
                    self.source.value = "Quét " + scanner.folder.name
                await self.list_sessions()

    async def choose(self, e):
        self.zones.shot = Image.fromarray(self.views[int(self.sample.value)])
        self.zones.result = None
        await self.zones.switch(e)
        await self.zones.test(e)

    async def clear(self, e):
        self.views = []
        self.partial = False
        self.draft = self.preview.content = None
        self.status.value = ""
        self.sample.value = None
        self.app.sync()

    async def accept(self, e):
        p = deepcopy(self.app.prefs)
        if self.app.runtime.busy or self.draft is None:
            return
        if p.zones or any(m.get("anchor") for m in p.markers):
            self.status.value = (
                "Bản đồ hiện có vùng hoặc mốc định vị. Giữ nguyên để tránh lệch tọa độ."
            )
            self.app.sync()
            return
        try:
            p.reference = await asyncio.to_thread(self.save_image, self.draft)
            p.layout, p.player, p.map_roi = "planet", "", []
            p.validate()
            async with self.app.saving:
                if not self.app.preview:
                    await asyncio.to_thread(p.save)
                self.app.prefs = p
            self.zones.reference, self.draft = self.draft, None
            self.preview.content = None
            self.zones.layout.value = "planet"
            self.zones.tool.value = "rectangle"
            self.zones.result = None
            self.status.value = (
                "Đã chọn bản đồ M. Vẽ vùng bên dưới rồi kiểm tra từng góc."
            )
            await self.zones.switch(e)
        except (OSError, ValueError) as exc:
            self.status.value = str(exc)
            self.app.sync()

    def sync(self):
        rt = self.app.runtime
        busy = rt.busy
        self.auto.disabled = busy or not rt.rec.target or self.app.preview
        self.zoom.disabled = busy or self.app.preview
        self.stop.visible = rt.mapping
        self.source.disabled = busy or self.app.preview
        self.import_maps.disabled = busy or not self.source.value or self.app.preview
        self.add_map.disabled = (
            busy or self.zones.shot is None or bool(self.sample.value)
        )
        self.use_map.visible = self.preview.visible = self.draft is not None
        self.draft_card.visible = self.draft is not None
        self.discard.visible = self.draft is not None
        self.sample.visible = (
            bool(self.views) and self.app.prefs.layout == "planet" and not self.draft
        )
        self.sample.disabled = self.use_map.disabled = self.discard.disabled = busy
        if rt.mapping:
            self.status.value = rt.map_progress
        self.status.visible = bool(self.status.value)

    def controls(self):
        return card(
            section("Bản đồ hành tinh · M", ft.Icons.MAP_OUTLINED, "#83A5FC"),
            note(
                "Chọn Petit Planet ở tab Ghi. Bấm quét rồi chuyển về game trong 15 giây. Ứng dụng có thể bấm M và kéo chuột trái. Không che game hoặc dùng chuột khi quét."
            ),
            self.zoom,
            self.auto,
            self.stop,
            self.status,
            self.source,
            self.import_maps,
            note(
                "Hoặc chụp từng góc khi M đang mở. Giữ cùng mức zoom và để các ảnh chồng lấn. F10 hủy quét."
            ),
            self.add_map,
            note("Chỉ kiểm tra và Dry-Run. Đóng M sẽ mất định vị và khóa lệnh thật."),
        )
