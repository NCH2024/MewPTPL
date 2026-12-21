"""Build a draft atlas without changing the current calibration until accepted."""

import asyncio
from copy import deepcopy

import cv2
import flet as ft
import numpy as np
from PIL import Image

from config.settings import ROOT
from safety.planet import normalized, scan, stitch
from ui.components import button, card, choice, note, section


class PlanetPanel:
    def __init__(self, zones, render_image, save_image):
        self.zones, self.app = zones, zones.app
        self.render_image, self.save_image = render_image, save_image
        self.sources = {}
        self.views = []
        self.draft = None
        self.source = choice("Phiên ghi để tìm ảnh M", [])
        self.import_maps = button(
            "Quét ảnh M trong phiên", self.collect, ft.Icons.MAP_OUTLINED
        )
        self.add_map = button("Thêm góc M vừa chụp", self.collect, ft.Icons.ADD, False)
        self.use_map = button("Dùng bản đồ đã ghép", self.accept, ft.Icons.CHECK)
        self.discard = ft.TextButton("Bỏ bản nháp", on_click=self.clear)
        self.preview = ft.Container()
        self.status = note()
        self.sample = choice("Kiểm tra góc M", [])
        self.sample.on_change = self.choose

    async def list_sessions(self):
        if self.app.preview:
            return
        paths = await asyncio.to_thread(
            lambda: sorted(ROOT.glob("*/actions.jsonl"), reverse=True)
        )
        self.sources = {f.parent.name: f.parent for f in paths}
        self.source.options = [ft.dropdown.Option(k, k[:15]) for k in self.sources]
        if self.source.value not in self.sources:
            self.source.value = next(iter(self.sources), None)
        self.app.sync()

    async def collect(self, e):
        rt = self.app.runtime
        with rt.lock:
            if rt.busy or rt.closed:
                return
            rt.mapping = True
            rt.cancel_map.clear()
        rt.map_progress = "Đang tìm các góc bản đồ…"
        self.app.sync()
        try:
            if e.control is self.add_map:
                frame = normalized(np.asarray(self.zones.shot))
                if frame is None:
                    raise ValueError(
                        "Chưa thấy bản đồ M. Chụp lại khi M đã mở ổn định ở 16:9."
                    )
                shots = [*self.views, frame]
            else:
                shots = await asyncio.to_thread(
                    scan,
                    [self.sources[self.source.value]],
                    rt.cancel_map,
                    lambda text: setattr(rt, "map_progress", text),
                )
            rt.map_progress = "Đang ghép địa hình…"
            atlas = await asyncio.to_thread(stitch, shots, rt.cancel_map)
            w, h = atlas.image.size
            src = await asyncio.to_thread(
                self.render_image, atlas.image, self.app.prefs, [], "preview", None
            )
            if rt.cancel_map.is_set():
                raise InterruptedError("Đã hủy quét.")
            self.preview.content = ft.InteractiveViewer(
                ft.Image(src_base64=src, width=268, height=268 * h / w),
                width=268,
                height=min(350, 268 * h / w),
                max_scale=6,
            )
            self.draft = atlas.image
            self.views = shots
            self.sample.options = [
                ft.dropdown.Option(str(i), f"Góc {i + 1}") for i in range(len(shots))
            ]
            self.sample.value = None
            self.status.value = (
                f"Nháp · ghép {atlas.accepted}/{atlas.total} góc. Kiểm tra đường nối trước khi lưu. "
                "Màu xám là khu vực chưa quét."
            )
        except (ValueError, OSError, cv2.error) as exc:
            self.status.value = str(exc) + (
                " Vẫn giữ bản nháp trước." if self.draft else ""
            )
        finally:
            rt.mapping = False
            rt.map_progress = ""
            self.app.sync()

    async def choose(self, e):
        self.zones.shot = Image.fromarray(self.views[int(self.sample.value)])
        self.zones.result = None
        await self.zones.switch(e)
        await self.zones.test(e)

    async def clear(self, e):
        self.views = []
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
        self.source.disabled = busy or self.app.preview
        self.import_maps.disabled = busy or not self.source.value or self.app.preview
        self.add_map.disabled = (
            busy or self.zones.shot is None or bool(self.sample.value)
        )
        self.use_map.visible = self.preview.visible = self.draft is not None
        self.discard.visible = self.draft is not None
        self.sample.visible = (
            bool(self.views) and self.app.prefs.layout == "planet" and not self.draft
        )
        self.sample.disabled = self.use_map.disabled = self.discard.disabled = busy
        if rt.mapping:
            self.status.value = rt.map_progress

    def controls(self):
        return card(
            section("Bản đồ hành tinh · M", ft.Icons.MAP_OUTLINED, "#83A5FC"),
            self.source,
            self.import_maps,
            self.status,
            self.preview,
            self.use_map,
            self.discard,
            note(
                "Hoặc chụp từng góc khi M đang mở. Giữ cùng mức zoom và để các ảnh chồng lấn. F10 hủy quét."
            ),
            self.add_map,
            note("Chỉ kiểm tra và Dry-Run. Đóng M sẽ mất định vị và khóa lệnh thật."),
        )
