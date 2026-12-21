"""Visual calibration. Clicks are relative to the image, never to the desktop."""

import asyncio
import base64
import io
from copy import deepcopy
from uuid import uuid4

import cv2
import flet as ft
import numpy as np
from PIL import Image, ImageDraw

from config.preferences import PROFILES, ZONE_TYPES, asset
from safety.nogo_zone import NoGoZoneBlocker
from ui.components import button, card, choice, label, note, section
from ui.planet import PlanetPanel

TOOLS = [
    ("map", "Cắt bản đồ tham chiếu"),
    ("roi", "Vị trí minimap khi chơi"),
    ("player", "Cắt biểu tượng người chơi"),
    ("rectangle", "Vẽ vùng chữ nhật"),
    ("polygon", "Vẽ vùng đa giác"),
    ("marker", "Mốc trực quan"),
    ("icon", "Vị trí biểu tượng tương tác"),
]
SHAPES = ("rectangle", "polygon")
ZONE_COLORS = {
    "blocked": "#FF536A",
    "pass": "#FFCE38",
    "water": "#459BFF",
    "farm": "#21CE82",
}


def extract_patch(image, box, tool):
    x, y, u, v = box
    w, h = image.size
    patch = image.crop((round(x * w), round(y * h), round(u * w), round(v * h)))
    if min(patch.size) < 8 or (
        tool != "icon" and np.asarray(patch.convert("L")).std() < 5
    ):
        raise ValueError("Vùng chọn quá nhỏ hoặc thiếu chi tiết")
    return patch


def save_image(image):
    PROFILES.mkdir(parents=True, exist_ok=True)
    name = uuid4().hex + ".png"
    image.save(asset(name))
    return name


def rectangle(points):
    (x, y), (u, v) = points
    return min(x, u), min(y, v), max(x, u), max(y, v)


def render_image(image, prefs, points, tool, result):
    if image is None:
        return None
    im = image.copy()
    if im.mode == "RGBA":
        background = Image.new("RGB", im.size, "#303139")
        background.paste(im, mask=im.getchannel("A"))
        im = background
    im.thumbnail((1100, 850))
    w, h = im.size
    pen = ImageDraw.Draw(im, "RGBA")

    def scaled(items):
        return [(round(x * w), round(y * h)) for x, y in items]

    if tool in SHAPES:
        for m in prefs.markers:
            if m.get("anchor"):
                x, y = scaled([m["anchor"]])[0]
                r = min(w, h) * prefs.buffer
                pen.ellipse(
                    (x - r, y - r, x + r, y + r),
                    fill=(245, 60, 90, 70),
                    outline="#FF536A",
                    width=2,
                )
        for z in prefs.zones:
            color = ZONE_COLORS[z.get("kind", "blocked")]
            rgb = bytes.fromhex(color[1:])
            pts = scaled(z["points"])
            if prefs.layout == "planet":
                pen.line(
                    pts + [pts[0]],
                    fill=(*rgb, 55),
                    width=max(1, round(2 * min(w, h) * prefs.buffer)),
                    joint="curve",
                )
            pen.polygon(pts, fill=(*rgb, 70), outline=color, width=3)
    if result and tool not in SHAPES and result.marker_box:
        x, y, bw, bh = result.marker_box
        pen.rectangle(
            (
                x * w / image.width,
                y * h / image.height,
                (x + bw) * w / image.width,
                (y + bh) * h / image.height,
            ),
            outline="#FF5B60",
            width=3,
        )
    if tool in SHAPES and result and result.position:
        x, y = result.position
        x, y = x * w / image.width, y * h / image.height
        pen.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#20E89F")
    if len(points) > 1:
        if tool == "polygon":
            pen.line(scaled(points), fill="#65DEFF", width=3)
        else:
            x, y, u, v = rectangle(points)
            pen.rectangle(scaled([(x, y), (u, v)]), outline="#65DEFF", width=3)
    for x, y in scaled(points):
        pen.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#65DEFF")
    buffer = io.BytesIO()
    im.save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode()


class Zones:
    def __init__(self, app):
        self.app = app
        self.shot = self.reference = self.result = None
        self.points = []
        self.editing = None
        self.info = note()
        self.help = note()
        self.result_note = note()
        self.status = label("")
        self.planet = PlanetPanel(self, render_image, save_image)
        self.kind = choice("Quyền trong vùng", list(ZONE_TYPES.items()), "blocked")
        self.tool = choice("Công cụ", TOOLS, "map")
        self.tool.on_change = self.switch
        self.name = ft.TextField(label="Tên vùng hoặc mốc", border_radius=16)
        self.layout = choice(
            "Bản đồ",
            [
                ("fixed", "Cố định"),
                ("moving", "Cuộn / xoay"),
                ("planet", "Hành tinh · M"),
            ],
            app.prefs.layout,
        )
        self.capture = button(
            "Chụp cửa sổ game", self.take, ft.Icons.CAMERA_ALT_OUTLINED
        )
        self.check = button("Kiểm tra trên ảnh vừa chụp", self.test, primary=False)
        self.confirm = button("Lưu lựa chọn", self.commit)
        self.undo = ft.TextButton("Hoàn tác", on_click=self.back)
        self.viewer = ft.Container(alignment=ft.alignment.center)
        self.display_size = None
        self.pair_tools = False
        self.items = ft.Column(spacing=3)
        self.sliders = {}
        for key, minimum, maximum, steps, factor in [
            ("threshold", 0.1, 20, 199, 100),
            ("interval", 0.5, 3, 25, 1),
            ("pixel", 1, 60, 59, 1),
            ("reverse_ms", 100, 500, 8, 1),
            ("buffer", 1, 30, 29, 100),
        ]:
            v = getattr(app.prefs, key) * factor
            self.sliders[key] = ft.Slider(
                min=minimum, max=maximum, divisions=steps, value=v, label="{value}"
            )
        self.apply = button("Lưu cấu hình", self.settings, primary=False)

    async def load(self):
        if self.app.prefs.reference:

            def read():
                with Image.open(asset(self.app.prefs.reference)) as image:
                    return image.convert(
                        "RGBA" if self.app.prefs.layout == "planet" else "RGB"
                    )

            try:
                self.reference = await asyncio.to_thread(read)
            except (OSError, ValueError):
                self.info.value = "Cần chụp lại bản đồ tham chiếu."
        if self.app.prefs.layout == "planet":
            self.tool.value = "rectangle"
        self.refresh_items()
        await self.draw()

    def refresh_items(self):
        self.items.controls = []
        p = self.app.prefs
        for kind, items in [("zones", p.zones), ("markers", p.markers)]:
            for idx, entry in enumerate(items):
                self.items.controls.append(
                    ft.Row(
                        [
                            ft.Icon(
                                ft.Icons.MAP_OUTLINED
                                if kind == "zones"
                                else ft.Icons.FLAG_OUTLINED,
                                size=18,
                            ),
                            ft.Text(
                                entry["name"]
                                + (
                                    " · " + ZONE_TYPES[entry.get("kind", "blocked")]
                                    if kind == "zones"
                                    else ""
                                ),
                                expand=True,
                            ),
                            ft.IconButton(
                                ft.Icons.EDIT_OUTLINED,
                                data=(kind, idx),
                                on_click=self.edit,
                            ),
                            ft.IconButton(
                                ft.Icons.DELETE_OUTLINE,
                                data=(kind, idx),
                                on_click=self.remove,
                            ),
                        ]
                    )
                )

    async def edit(self, e):
        kind, idx = e.control.data
        entry = getattr(self.app.prefs, kind)[idx]
        self.tool.value = "polygon" if kind == "zones" else "marker"
        self.editing = (kind, idx)
        self.kind.value = entry.get("kind", "blocked")
        self.name.value = entry["name"]
        self.points = list(entry.get("points", []))
        await self.draw()

    async def remove(self, e):
        kind, idx = e.control.data
        getattr(self.app.prefs, kind).pop(idx)
        self.refresh_items()
        await self.app.save()
        await self.switch(e)

    async def settings(self, e):
        p = self.app.prefs
        if (self.layout.value == "planet") != (p.layout == "planet"):
            self.layout.value = p.layout
            self.info.value = "Dùng bản đồ đã ghép để bật chế độ M, hoặc cắt lại bản đồ để dùng minimap."
            self.app.sync()
            return
        for key, control in self.sliders.items():
            value = control.value
            if key in ("threshold", "buffer"):
                value /= 100
            setattr(p, key, round(value, 4))
        p.layout = self.layout.value
        self.result = None
        await self.app.save()
        self.info.value = "Đã cập nhật cấu hình. Kiểm tra lại vị trí."
        await self.draw()

    async def switch(self, e):
        self.editing = None
        self.kind.value = "blocked"
        self.points = []
        self.name.value = ""
        await self.draw()

    async def take(self, e):
        self.info.value = "Chuyển sang game trong 12 giây…"
        self.app.sync()
        try:
            self.shot = await asyncio.to_thread(self.app.runtime.snapshot)
            self.planet.sample.value = None
            self.result = None
            self.info.value = "Đã chụp. Chọn công cụ và đánh dấu trên ảnh."
            await self.switch(e)
        except (OSError, ValueError, RuntimeError) as err:
            self.info.value = str(err)
        self.app.sync()

    async def test(self, e):
        if self.shot is None:
            return
        self.result = None
        shot = self.shot
        prefs = deepcopy(self.app.prefs)
        try:

            def evaluate():
                return NoGoZoneBlocker(prefs).check(np.asarray(shot))

            r = await asyncio.to_thread(evaluate)
            if self.shot is not shot or self.app.prefs != prefs:
                return
            self.result = r
            self.info.value = f"{r.state} · {r.reason}" + (
                f" · {r.score:.0%}" if r.score else ""
            )
            if r.position:
                self.info.value += f" · x {r.position[0]:.0f}, y {r.position[1]:.0f}"
            await self.draw()
        except (OSError, ValueError, cv2.error) as err:
            self.info.value = str(err)
            await self.draw()

    async def back(self, e):
        if self.points:
            self.points.pop()
        await self.draw()

    async def point(self, e):
        if self.app.runtime.busy:
            return
        if self.tool.value != "polygon" and len(self.points) == 2:
            self.points = []
        if not (0 <= e.local_x <= self.width and 0 <= e.local_y <= self.height):
            return
        self.points.append(
            [
                max(0, min(1, e.local_x / self.width)),
                max(0, min(1, e.local_y / self.height)),
            ]
        )
        await self.draw()

    def resize_images(self):
        def fit(viewer, img, size):
            w, h = size
            scale = min(self.app.map_width / w, self.app.map_height / h)
            viewer.width = img.width = w * scale
            viewer.height = img.height = h * scale
            return viewer.width, viewer.height

        if self.planet.draft is not None:
            preview = self.planet.preview.content
            fit(preview, preview.content, self.planet.draft.size)
        if self.display_size and isinstance(self.viewer.content, ft.InteractiveViewer):
            viewer = self.viewer.content
            self.width, self.height = fit(
                viewer, viewer.content.content, self.display_size
            )

    async def draw(self):
        shape = self.tool.value in SHAPES
        self.kind.visible = shape and self.app.prefs.layout == "planet"
        image = self.reference if shape else self.shot
        self.name.visible = shape or self.tool.value == "marker"
        self.help.value = (
            "Hãy đứng cạnh mốc khi chụp. Vị trí của bạn sẽ là tâm vùng bảo tồn dự phòng."
            if self.tool.value == "marker"
            else "Chạm hai góc hoặc lần lượt các đỉnh. Cuộn để phóng to."
        )
        if image is None:
            self.display_size = None
            self.viewer.content = note(
                "Cần bản đồ tham chiếu."
                if shape
                else "Chưa có ảnh. Chọn cửa sổ ở tab Ghi trước."
            )
        else:
            content = await asyncio.to_thread(
                render_image,
                image,
                self.app.prefs,
                list(self.points),
                self.tool.value,
                self.result,
            )
            img = ft.Image(
                src_base64=content,
                fit=ft.ImageFit.FILL,
            )
            if (
                isinstance(self.viewer.content, ft.InteractiveViewer)
                and self.display_size == image.size
            ):
                self.viewer.content.content.content.src_base64 = content
            else:
                self.viewer.content = ft.InteractiveViewer(
                    ft.GestureDetector(img, on_tap_up=self.point),
                    min_scale=1,
                    max_scale=6,
                )
            self.display_size = image.size
            self.resize_images()
        self.app.sync()

    async def commit(self, e):
        p = deepcopy(self.app.prefs)
        tool = self.tool.value
        name = self.name.value.strip()
        try:
            if tool in SHAPES:
                if self.reference is None or len(self.points) < (
                    3 if tool == "polygon" else 2
                ):
                    raise ValueError("Cần ảnh bản đồ và đủ đỉnh")
                pts = self.points
                if tool == "rectangle":
                    x, y, u, v = rectangle(pts)
                    pts = [[x, y], [u, y], [u, v], [x, v]]
                area = sum(
                    a[0] * b[1] - a[1] * b[0] for a, b in zip(pts, pts[1:] + pts[:1])
                )
                if abs(area) * self.reference.width * self.reference.height < 10:
                    raise ValueError("Vùng quá nhỏ hoặc đa giác không hợp lệ")
                entry = {"name": name or f"Vùng {len(p.zones) + 1}", "points": pts}
                if p.layout == "planet":
                    entry["kind"] = self.kind.value
                group = p.zones
            else:
                if self.shot is None or len(self.points) != 2:
                    raise ValueError("Chọn hai góc đối diện trên ảnh")
                x, y, u, v = rectangle(self.points)
                box = [x, y, u, v]
                patch = await asyncio.to_thread(extract_patch, self.shot, box, tool)
                if tool == "map":
                    if p.zones or any(m.get("anchor") for m in p.markers):
                        raise ValueError(
                            "Hãy xóa các vùng và mốc đã định vị trước khi thay bản đồ"
                        )
                    p.reference = await asyncio.to_thread(save_image, patch)
                    if p.layout == "planet":
                        p.layout = self.layout.value = "fixed"
                    p.map_roi = box
                    p.player = ""
                    self.reference = patch
                elif tool == "player":
                    p.player = await asyncio.to_thread(save_image, patch)
                elif tool == "roi":
                    p.map_roi = box
                elif tool == "icon":
                    p.icon_roi = box
                else:
                    group = p.markers

                    def locate():
                        return NoGoZoneBlocker(p).anchor(np.asarray(self.shot))

                    anchor = await asyncio.to_thread(locate)
                    entry = {
                        "anchor": anchor,
                        "name": name or f"Mốc {len(group) + 1}",
                        "file": await asyncio.to_thread(save_image, patch),
                    }
            if tool in SHAPES or tool == "marker":
                if self.editing:
                    group[self.editing[1]] = entry
                else:
                    group.append(entry)
            p.validate()
            self.app.prefs = p
            await self.app.save()
            self.refresh_items()
            self.info.value = "Đã cập nhật. Chụp và kiểm tra trước khi chạy."
            if tool == "marker" and not entry.get("anchor"):
                self.info.value = "Mốc chỉ chặn khi nhìn thấy. Hãy hiệu chỉnh, đăng ký lại cạnh mốc hoặc vẽ vùng cấm."
            self.result = None
            await self.switch(e)
        except (ValueError, OSError) as err:
            self.info.value = str(err)
            self.app.sync()

    def sync(self):
        p = self.app.prefs
        busy = self.app.runtime.busy
        self.planet.sync()
        self.tool.disabled = self.kind.disabled = busy
        self.status.value = f"{len(p.zones)} vùng   •   {len(p.markers)} mốc"
        self.result_note.visible = self.result is not None
        self.result_note.value = self.info.value if self.result else ""
        self.capture.disabled = busy or self.app.preview
        self.check.disabled = busy or self.shot is None
        self.items.disabled = self.apply.disabled = busy
        self.confirm.disabled = (
            busy
            or (p.layout == "planet" and self.tool.value in ("player", "roi"))
            or (
                len(self.points) < 3
                if self.tool.value == "polygon"
                else len(self.points) != 2
            )
        )
        self.undo.disabled = not self.points

    def controls(self):
        s = self.sliders
        tools = [self.tool, self.kind]
        if self.pair_tools:
            tools = [ft.Row(tools, spacing=12)]
        return [
            self.planet.controls(),
            self.planet.draft_card,
            card(
                section("Bảo tồn", ft.Icons.SHIELD_OUTLINED, "#28B58C"),
                self.status,
                self.items,
                self.capture,
                self.info,
            ),
            card(
                *tools,
                self.viewer,
                self.help,
                self.name,
                self.undo,
                self.confirm,
                self.planet.sample,
                self.check,
                self.result_note,
            ),
            card(
                label("Định vị"),
                self.layout,
                note("Vùng đệm (% cạnh ngắn)"),
                s["buffer"],
            ),
            card(
                label("Phát hiện kẹt"),
                note("Chuyển động tối thiểu (%)"),
                s["threshold"],
                note("Khoảng kiểm tra (giây)"),
                s["interval"],
                note("Ngưỡng pixel"),
                s["pixel"],
                note("Thời gian lùi (ms)"),
                s["reverse_ms"],
                self.apply,
            ),
        ]
