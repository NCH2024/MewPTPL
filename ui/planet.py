"""Build a draft atlas without changing the current calibration until accepted."""

import asyncio
from copy import deepcopy

import cv2 as cv
import flet as ft
import numpy as np
from PIL import Image

from config.preferences import asset
from config.settings import ROOT
from controller.map_scanner import (
    SCANS,
    MapScanner,
    interrupted,
    read_tiles,
    scan_rows,
    slider,
)
from safety.atlas import check_cancel
from safety.map_transfer import transfer
from safety.planet import normalized, player, scan, stitch
from ui.components import button, card, choice, note, section


def visible_players(shots, cancel):
    found = set()
    for i, frame in enumerate(shots):
        check_cancel(cancel)
        if player(frame):
            found.add(i)
    return found


def read_draft(folder):
    with Image.open(folder / "draft.png") as image:
        if image.mode != "RGBA" or max(image.size) > 4608 or not image.getbbox():
            raise ValueError("Bản nháp không hợp lệ. Hãy ghép lại từ ảnh đã lưu.")
        return image.copy()


def write_draft(folder, image):
    path = folder / "draft.png"
    tmp = path.with_suffix(".tmp")
    image.save(tmp, format="PNG")
    tmp.replace(path)


class PlanetPanel:
    def __init__(self, zones, render_image, save_image):
        self.zones, self.app = zones, zones.app
        self.render_image, self.save_image = render_image, save_image
        self.sources = {}
        self.cached = set()
        self.views = []
        self.rows = ()
        self.draft = None
        self.pending = None
        self.active = note()
        self.notice = note()
        self.partial = False
        self.auto = button("Quét bản đồ tự động", self.collect, ft.Icons.PLAY_ARROW)
        self.stop = button("Hủy quét · F10", self.app.stop, ft.Icons.STOP, False)
        self.source = choice("Lần quét hoặc phiên ghi", [])
        self.source.on_change = lambda e: self.app.sync()
        self.reopen = button(
            "Mở bản nháp đã lưu", self.collect, ft.Icons.FOLDER_OPEN, False
        )
        self.import_maps = button(
            "Ghép từ ảnh đã lưu", self.collect, ft.Icons.MAP_OUTLINED, False
        )
        self.add_map = button("Thêm góc M vừa chụp", self.collect, ft.Icons.ADD, False)
        self.use_map = button("Dùng bản đồ đã ghép", self.accept, ft.Icons.CHECK)
        self.confirm = button("Xác nhận lưu bản đồ", self.accept, ft.Icons.CHECK)
        self.discard = ft.TextButton("Bỏ bản nháp", on_click=self.clear)
        self.preview = ft.Container(alignment=ft.alignment.center)
        self.draft_card = card(
            section("Bản đồ nháp", ft.Icons.MAP_OUTLINED, "#83A5FC"),
            self.preview,
            self.notice,
            self.use_map,
            self.confirm,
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
        self.cached = await asyncio.to_thread(
            lambda: {p.parent for p in SCANS.glob("*/draft.png")}
        )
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
        cached = e.control is self.reopen
        rows = ()
        partial = False
        rt.map_progress = "Đang tìm các góc bản đồ…"
        self.app.sync()
        try:
            if live:
                scanner = MapScanner(rt.desktop, target, rt.cancel_map, progress)
                shots = await asyncio.to_thread(scanner.run)
                folder = scanner.folder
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
                rows = self.rows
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
                    if cached:
                        raise ValueError("Hãy chọn một lần quét có bản nháp.")
                    shots = await asyncio.to_thread(
                        scan, [source], rt.cancel_map, progress
                    )
            rt.map_progress = "Đang mở bản nháp…" if cached else "Đang ghép địa hình…"
            if folder is not None:
                rows = await asyncio.to_thread(scan_rows, folder, len(shots))
            if cached:
                draft = await asyncio.to_thread(read_draft, folder)
                summary = f"Đã mở bản nháp · {len(shots)} ảnh nguồn."
            else:
                atlas = await asyncio.to_thread(
                    stitch, shots, rt.cancel_map, progress, rows=rows
                )
                draft = atlas.image
                summary = f"Nháp · ghép {atlas.accepted}/{atlas.total} góc."
                if folder is not None and not rt.cancel_map.is_set():
                    await asyncio.to_thread(write_draft, folder, draft)
            rt.map_progress = "Đang tìm góc M có nhân vật…"
            found = await asyncio.to_thread(visible_players, shots, rt.cancel_map)
            src = await asyncio.to_thread(
                self.render_image, draft, self.app.prefs, [], "preview", None
            )
            if rt.cancel_map.is_set():
                raise InterruptedError("Đã hủy quét.")
            self.pending = None
            self.draft = draft
            self.preview.content = ft.InteractiveViewer(
                ft.Image(src_base64=src), max_scale=6
            )
            self.zones.resize_images()
            self.partial = partial
            self.views = shots
            self.rows = rows
            self.sample.options = [
                ft.dropdown.Option(
                    str(i), f"Góc {i + 1}" + (" · Có nhân vật" if i in found else "")
                )
                for i in sorted(range(len(shots)), key=lambda i: i not in found)
            ]
            self.sample.value = None
            self.notice.value = self.status.value = (
                "Lần quét bị ngắt. " if partial else ""
            ) + (
                f"{summary} Kiểm tra đường nối trước khi lưu. "
                "Màu xám là khu vực chưa quét. Có thể chụp thêm góc M để bù."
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
                if scanner.folder is not None and scanner.tiles:
                    self.source.value = "Quét " + scanner.folder.name
                await self.list_sessions()

    async def choose(self, e):
        self.zones.shot = Image.fromarray(self.views[int(self.sample.value)])
        self.zones.result = None
        await self.zones.switch(e)
        await self.zones.test(e)

    async def clear(self, e):
        if self.app.runtime.busy:
            return
        self.pending = None
        self.views = []
        self.rows = ()
        self.partial = False
        self.draft = self.preview.content = None
        self.status.value = ""
        self.sample.value = None
        self.app.sync()

    async def accept(self, e):
        rt = self.app.runtime
        draft = self.draft
        confirming = getattr(e, "control", None) is self.confirm
        with rt.lock:
            if rt.busy or rt.closed or draft is None:
                return
            rt.mapping = True
            rt.cancel_map.clear()
        original = deepcopy(self.app.prefs)
        protected = original.zones or any(m.get("anchor") for m in original.markers)
        rt.map_progress = (
            "Đang đối chiếu các vùng…"
            if protected and not confirming
            else "Đang lưu bản đồ…"
        )
        self.notice.value = rt.map_progress
        self.app.sync()

        def check_current():
            if rt.cancel_map.is_set() or rt.closed:
                raise InterruptedError("Đã hủy.")
            if self.app.prefs != original or draft is not self.draft:
                raise ValueError("Cấu hình đã đổi. Hãy xem lại bản nháp.")

        try:
            if confirming:
                if (
                    not self.pending
                    or self.pending[0] != original
                    or self.pending[1] is not draft
                ):
                    raise ValueError("Cấu hình đã đổi. Hãy xem lại bản nháp.")
                p = self.pending[2]
            elif protected:
                p = await asyncio.to_thread(
                    transfer, original, self.zones.reference, draft
                )
                src = await asyncio.to_thread(
                    self.render_image, draft, p, [], "polygon", None
                )
                check_current()
                self.pending = original, draft, p
                self.preview.content = ft.InteractiveViewer(
                    ft.Image(src_base64=src), max_scale=6
                )
                self.zones.resize_images()
                anchors = sum(bool(m.get("anchor")) for m in p.markers)
                self.status.value = self.notice.value = (
                    f"Xem trước · {len(p.zones)} vùng, {anchors} mốc định vị. "
                    "Kiểm tra đường viền trên bản mới. Chỉ xác nhận nếu đúng vị trí."
                )
                return
            else:
                p = deepcopy(original)
            async with self.app.saving:
                check_current()
                p.reference = await asyncio.to_thread(self.save_image, draft)
                p.layout, p.player, p.map_roi = "planet", "", []
                p.validate()
                if not self.app.preview and original.reference:
                    backup = asset(original.reference).with_suffix(".previous.json")
                    await asyncio.to_thread(original.save, backup)
                check_current()
                if not self.app.preview:
                    await asyncio.to_thread(p.save)
                self.app.prefs = p
            self.zones.reference = draft
            self.draft = self.pending = self.preview.content = None
            self.zones.layout.value = "planet"
            self.zones.tool.value = "rectangle"
            self.zones.result = None
            self.zones.refresh_items()
            self.status.value = f"Đã lưu bản đồ M · {len(p.zones)} vùng. Chọn góc có nhân vật để kiểm tra hoặc chụp M ở cùng mức zoom."
        except (OSError, ValueError, cv.error) as exc:
            self.pending = None
            self.status.value = self.notice.value = f"Chưa đổi bản đồ chính. {exc}"
        finally:
            rt.mapping = False
            rt.map_progress = ""
            self.app.sync()
        if self.draft is None:
            await self.zones.switch(e)

    def sync(self):
        rt = self.app.runtime
        busy = rt.busy
        p = self.app.prefs
        image = self.zones.reference
        self.active.value = (
            f"Đang dùng bản đồ M · {image.width} × {image.height} · {len(p.zones)} vùng"
            if p.layout == "planet" and image is not None
            else "Chưa có bản đồ M đang dùng."
        )
        if self.pending and not busy and self.pending[0] != p:
            self.pending = None
            self.notice.value = "Cấu hình đã đổi. Hãy xem lại vùng trước khi lưu."
        self.auto.disabled = busy or not rt.rec.target or self.app.preview
        self.stop.visible = rt.mapping
        self.source.disabled = busy or self.app.preview
        self.import_maps.disabled = busy or not self.source.value or self.app.preview
        self.reopen.visible = self.sources.get(self.source.value) in self.cached
        self.reopen.disabled = busy
        self.add_map.disabled = (
            busy or self.zones.shot is None or bool(self.sample.value)
        )
        self.preview.visible = self.draft is not None
        self.use_map.visible = self.draft is not None and self.pending is None
        self.use_map.text = (
            "Xem trước vùng trên bản mới"
            if p.zones or any(m.get("anchor") for m in p.markers)
            else "Lưu và dùng bản đồ"
        )
        self.confirm.visible = self.pending is not None
        self.confirm.disabled = busy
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
            self.active,
            note(
                "Chọn Petit Planet ở tab Ghi. Trong game, mở M và tự zoom tối đa. Bấm quét rồi chuyển về game trong 15 giây. Để yên chuột và giữ nguyên zoom. F10 để dừng."
            ),
            self.auto,
            self.stop,
            self.status,
            self.source,
            self.reopen,
            self.import_maps,
            note(
                "Hoặc chụp từng góc khi M đang mở. Giữ cùng mức zoom và để các ảnh chồng lấn. F10 hủy quét."
            ),
            self.add_map,
            note("Chỉ kiểm tra và Dry-Run. Đóng M sẽ mất định vị và khóa lệnh thật."),
        )
