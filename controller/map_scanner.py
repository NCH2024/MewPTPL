"""Dedicated, opt-in M-screen capture. No recorder, policy, or agent actions."""

import json
from datetime import datetime
from uuid import uuid4

import cv2 as cv
import numpy as np
from PIL import Image

from config.preferences import PROFILES
from safety.atlas import MAX_VIEWS, check_cancel
from safety.planet import normalized

SCANS = PROFILES / "scans"


def slider(frame):
    """Read the gold thumb on the left zoom track in 960x540 coordinates."""
    hsv = cv.cvtColor(frame[182:314, 23:48], cv.COLOR_RGB2HSV)
    gold = cv.inRange(hsv, (12, 100, 165), (29, 255, 255))
    blobs = cv.connectedComponentsWithStats(gold)[2][1:]
    centers = [
        182 + y + h // 2
        for x, y, w, h, area in blobs
        if 16 <= w <= 25 and 15 <= h <= 31 and area >= 230
    ]
    return int(centers[0]) if len(centers) == 1 else None


def gameplay(rgb):
    # Only allow the M shortcut when the Tab tool circle and the three
    # bottom-left key labels are visible. Menus and loading screens fail closed.
    gray = cv.cvtColor(
        cv.resize(rgb, (960, 540), interpolation=cv.INTER_AREA), cv.COLOR_RGB2GRAY
    )
    if np.mean(gray[414:442, 899:927] > 180) < 0.6:
        return False
    for x, y in [(32, 517), (75, 517), (118, 517), (914, 455)]:
        key = gray[y - 6 : y + 6, x - 8 : x + 8]
        if (key < 110).sum() < 35 or (key > 190).sum() < 6:
            return False
    return True


def thumbnail(frame):
    return cv.resize(frame[65:360, 170:805], (160, 74), interpolation=cv.INTER_AREA)


def movement(before, after, axis, sign):
    if cv.absdiff(thumbnail(before), thumbnail(after)).mean() < 3:
        return 0
    # Search for consensus across patches, allowing local perspective changes.
    a, b = [cv.cvtColor(f, cv.COLOR_RGB2GRAY) for f in (before, after)]
    if axis:
        a, b = a.T, b.T
        xs, ys = range(90, 365, 38), range(220, 750, 70)
    else:
        xs, ys = range(195, 780, 52), range(95, 350, 50)
    left, right = (55, 370) if axis else (135, 825)
    votes = np.zeros(390)
    for y in ys:
        for x in xs:
            patch = a[y - 20 : y + 20, x - 20 : x + 20]
            if patch.std() < 9:
                continue
            low, high = (x - 16, right) if sign > 0 else (left, x + 16)
            if high - low < 40:
                continue
            scores = cv.matchTemplate(
                b[y - 44 : y + 44, low:high], patch, cv.TM_CCOEFF_NORMED
            )
            _, quality, _, (px, _) = cv.minMaxLoc(scores)
            d = sign * (px + low + 20 - x)
            if quality > 0.63 and 0 < d < len(votes):
                votes[d] += quality**3
    smooth = np.convolve(votes, np.hanning(39), mode="same")
    if smooth.max() < 1.35:
        return None
    return int(np.argmax(smooth))


def interrupted(folder):
    try:
        info = json.loads((folder / "scan.json").read_text(encoding="utf-8"))
        return not isinstance(info, dict) or info.get("status") != "swept"
    except (OSError, ValueError):
        return True


def read_tiles(folder, cancel):
    tiles = []
    paths = sorted(folder.glob("tile_*.png"))
    if len(paths) > MAX_VIEWS:
        raise ValueError("Thư mục có quá nhiều góc.")
    for path in paths:
        check_cancel(cancel)
        with Image.open(path) as img:
            if img.size != (960, 540):
                raise ValueError(f"Sai kích thước {path.name}")
            frame = normalized(np.asarray(img.convert("RGB")))
        if frame is None or slider(frame) is None:
            raise ValueError(f"Ảnh M không hợp lệ · {path.name}")
        tiles.append(frame)
    return tiles


class MapScanner:
    def __init__(self, desktop, target, cancel, progress):
        self.desktop, self.target = desktop, target
        self.cancel, self.progress = cancel, progress
        self.folder = None
        self.tiles = []
        self.log = []
        self.seen = []
        self.steps = [225, 125]
        self.zoom = None
        self.zoom_log = []
        self.warning = ""

    def guard(self, delay=0):
        if delay:
            self.cancel.wait(delay)
        check_cancel(self.cancel)
        if (
            not self.desktop.focus(self.target)
            or self.desktop.rect(self.target) != self.box
        ):
            raise RuntimeError(
                "Đã dừng vì game mất focus, di chuyển hoặc đổi kích thước."
            )

    def capture(self):
        self.guard()
        img = np.asarray(self.desktop.grab(self.camera, self.box))
        self.guard()
        return img

    def stable(self, opening=False, zooming=False):
        prev = None
        last_thumb = None
        count = 0
        for _ in range(36):
            self.guard(0.12)
            frame = normalized(self.capture())
            thumb = slider(frame) if frame is not None else None
            if thumb is None:
                if not (opening or zooming):
                    raise RuntimeError("Mất bản đồ M. Đã dừng kéo.")
                prev = None
                continue
            small = thumbnail(frame)
            count = (
                count + 1
                if prev is not None
                and abs(thumb - last_thumb) <= 1
                and cv.absdiff(prev, small).mean() < 2.5
                else 1
            )
            prev = small
            last_thumb = thumb
            if count >= (4 if zooming else 3):
                if self.zoom is not None and abs(thumb - self.zoom) > 3:
                    raise RuntimeError("Zoom đã thay đổi khi quét.")
                return frame
        raise RuntimeError("Không thấy bản đồ M ổn định. Mở M và thử lại ở 16:9.")

    def cursor(self, x, y):
        self.guard()
        box = self.box
        self.device.cursor(
            box["left"] + round(x * box["width"] / 960),
            box["top"] + round(y * box["height"] / 540),
        )

    def prepare_mouse(self, frame, start, *, zoom=False):
        if self.device.down("mouse_left") or self.device.down("mouse_right"):
            raise RuntimeError("Hãy nhả các nút chuột trước khi quét.")
        # Validate both zoom icons before hover can obscure one of them.
        if not zoom:
            self.cursor(*start)
            self.guard(0.06)
        current = normalized(self.capture())
        knob = slider(current) if current is not None else None
        if (
            knob is None
            or abs(knob - slider(frame)) > 3
            or cv.absdiff(thumbnail(frame), thumbnail(current)).mean() > 5
        ):
            raise RuntimeError("Ảnh M thay đổi trước thao tác chuột. Đã dừng.")
        if zoom:
            self.cursor(*start)
            self.guard(0.04)
        if self.device.down("mouse_left") or self.device.down("mouse_right"):
            raise RuntimeError("Hãy nhả các nút chuột trước khi quét.")
        self.guard()

    def drag(self, frame, start, delta):
        self.prepare_mouse(frame, start)
        self.device.key("mouse_left", True)
        try:
            self.guard(0.05)
            for i in range(1, 19):
                t = i / 18
                ratio = t * t * (3 - 2 * t)
                self.cursor(start[0] + delta[0] * ratio, start[1] + delta[1] * ratio)
                self.guard(0.018)
                if i in (6, 12):
                    current = normalized(self.capture())
                    if current is None or slider(current) is None:
                        raise RuntimeError("Mất bản đồ M. Đã dừng kéo.")
            self.guard(0.1)
        finally:
            self.device.key("mouse_left", False)
        self.cursor(100, 90)
        self.guard(0.22)
        return self.stable()

    def zoom_to(self, frame, up):
        # Use discrete +/- presses. The thumb can be obscured by hover or
        # animation during a drag. Re-read it only after parking the pointer.
        direction = "in" if up else "out"
        stalled = 0
        for attempt in range(21):
            thumb = slider(frame)
            if (up and thumb <= 207) or (not up and thumb >= 290):
                return frame
            if stalled >= 2 or attempt == 20:
                break
            self.progress(
                f"{'Phóng to' if up else 'Thu nhỏ'} · bước {attempt + 1} · F10 dừng"
            )
            self.prepare_mouse(frame, (35, 169 if up else 328), zoom=True)
            self.device.key("mouse_left", True)
            try:
                self.guard(0.075)
            finally:
                self.device.key("mouse_left", False)
            self.cursor(100, 90)
            self.guard(0.22)
            frame = self.stable(zooming=True)
            new = slider(frame)
            self.zoom_log.append(
                {"direction": direction, "before": thumb, "after": new}
            )
            change = (thumb - new) if up else (new - thumb)
            if change < -2:
                raise RuntimeError(
                    "Zoom đổi ngược hướng. Đã dừng, hãy thử giữ zoom hiện tại."
                )
            stalled = stalled + 1 if change < 2 else 0
        self.warning = "Không đạt mức zoom yêu cầu. Đã dùng mức ổn định hiện tại."
        self.progress(self.warning)
        return frame

    def save_tile(self, frame, row):
        sample = thumbnail(frame)
        if any(cv.absdiff(sample, old).mean() < 2 for old in self.seen):
            raise RuntimeError("Quay lại góc đã chụp. Đã dừng để tránh quét lặp.")
        if len(self.tiles) >= MAX_VIEWS:
            raise ValueError(f"Đã đạt {MAX_VIEWS} góc. Giảm zoom rồi quét lại.")
        name = f"tile_{len(self.tiles):03d}.png"
        path = self.folder / name
        tmp = path.with_suffix(".tmp")
        Image.fromarray(frame).save(tmp, format="PNG", compress_level=2)
        tmp.replace(path)
        self.tiles.append(frame)
        self.seen.append(sample)
        self.log.append({"file": name, "row": row})
        self.progress(f"Hàng {row + 1} · đã lưu {len(self.tiles)} góc · F10 dừng")

    def advance(self, frame, axis, sign):
        # Confirm a boundary twice. Use measured displacement to adjust the next
        # step, keeping approximately half of the useful terrain in common.
        target = (245, 135)[axis]
        for _ in range(2):
            step = self.steps[axis] * sign
            delta = (step, 0) if axis == 0 else (0, step)
            start = (480 - delta[0] // 2, 220 - delta[1] // 2)
            new = self.drag(frame, start, delta)
            distance = movement(frame, new, axis, sign)
            if distance is None:
                raise RuntimeError(
                    "Không xác nhận được hướng kéo. Thử giảm zoom hoặc bổ sung góc thủ công."
                )
            if distance > target * 1.45:
                raise RuntimeError("Bản đồ trượt quá xa. Giảm zoom và thử lại.")
            if distance:
                if distance > target * 0.7:
                    self.steps[axis] = int(
                        np.clip(abs(step) * target / distance, 60, (340, 200)[axis])
                    )
                return new, True
            frame = new
        return frame, False

    def sweep(self, frame):
        for axis in (0, 1):
            self.progress("Đang tìm mép trái…" if not axis else "Đang tìm mép trên…")
            for _ in range(20):
                frame, moved = self.advance(frame, axis, 1)
                if not moved:
                    break
            else:
                raise RuntimeError("Chưa tìm được mép bản đồ sau 20 lần kéo.")
        direction = -1
        row = 0
        self.save_tile(frame, row)
        while True:
            frame, moved = self.advance(frame, 0, direction)
            if not moved:
                frame, moved = self.advance(frame, 1, -1)
                if not moved:
                    if len(self.tiles) == 1:
                        raise RuntimeError(
                            "Không thấy bản đồ dịch chuyển. Kiểm tra thao tác kéo chuột trái."
                        )
                    return
                row += 1
                direction *= -1
            self.save_tile(frame, row)

    def run(self, auto_zoom=True):
        title = self.desktop.windows().get(self.target, "")
        if "".join(title.lower().split()) != "petitplanet":
            raise ValueError("Chọn đúng cửa sổ Petit Planet trong tab Ghi.")
        self.progress("Chuyển về Petit Planet trong 15 giây · F10 hủy")
        for _ in range(150):
            check_cancel(self.cancel)
            if self.desktop.focus(self.target):
                break
            self.cancel.wait(0.1)
        else:
            raise TimeoutError("Hết thời gian chờ chuyển về game.")
        self.box = self.desktop.rect(self.target)
        if (
            self.box["height"] < 540
            or self.box["width"] < 960
            or abs(self.box["width"] / self.box["height"] - 16 / 9) > 0.04
        ):
            raise ValueError("Cần cửa sổ game 16:9, từ 960 × 540.")
        self.device = self.desktop.WindowsInput(self.target)
        self.guard(0.5)
        with self.desktop.capture() as self.camera:
            rgb = self.capture()
            if normalized(rgb) is None and gameplay(rgb):
                self.guard(0.2)
                if gameplay(self.capture()) and not self.device.down("m"):
                    self.guard()
                    self.device.key("m", True)
                    try:
                        self.guard(0.07)
                    finally:
                        self.device.key("m", False)
            frame = self.stable(opening=True)
            self.folder = SCANS / (
                datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:6]
            )
            self.folder.mkdir(parents=True)
            status = "interrupted"
            error = ""
            phase = "zoom_out"
            try:
                if auto_zoom:
                    self.progress("Chụp toàn cảnh và phóng to…")
                    frame = self.zoom_to(frame, False)
                    if not self.warning:
                        Image.fromarray(frame).save(self.folder / "overview.png")
                        phase = "zoom_in"
                        frame = self.zoom_to(frame, True)
                self.zoom = slider(frame)
                phase = "sweep"
                self.sweep(frame)
                self.guard()
                status = "swept"
                return self.tiles
            except Exception as exc:
                error = str(exc)
                raise
            finally:
                info = {
                    "status": status,
                    "slider_y": self.zoom,
                    "tiles": self.log,
                    "phase": phase,
                    "error": error,
                    "warning": self.warning,
                    "zoom_steps": self.zoom_log,
                    "size": [self.box["width"], self.box["height"]],
                }
                (self.folder / "scan.json").write_text(
                    json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
                )
