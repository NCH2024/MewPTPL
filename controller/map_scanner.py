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
    # The filled rail (18 px) joins the thumb (25 px) at higher zoom.
    # Only the thumb spans both shoulders, regardless of the rail's length.
    left = np.count_nonzero(gold[:, :4], axis=1)
    right = np.count_nonzero(gold[:, -4:], axis=1)
    wide = (left >= 2) & (right >= 2) & (np.count_nonzero(gold, axis=1) >= 20)
    edges = np.flatnonzero(np.diff(np.r_[False, wide, False]))
    centers = [
        (start + end) // 2
        for start, end in edges.reshape(-1, 2)
        if 7 <= end - start <= 21
    ]
    if len(centers) != 1:
        return None
    y = int(centers[0])
    if not 198 <= 182 + y <= 298:
        return None
    # Reject short horizontal streaks without the rounded top and bottom.
    if not (gold[y - 10, 12] and gold[y + 10, 12]):
        return None
    return 182 + y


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


def same_edge(previous, current):
    """Compare this row's end with the start of the row just above it."""
    patch = cv.cvtColor(previous[255:355, 320:640], cv.COLOR_RGB2GRAY)
    if patch.std() < 8:
        return False
    area = cv.cvtColor(current[55:355, 240:720], cv.COLOR_RGB2GRAY)
    scores = cv.matchTemplate(area, patch, cv.TM_CCOEFF_NORMED)
    _, quality, _, (x, y) = cv.minMaxLoc(scores)
    return quality >= 0.72 and abs(x - 80) <= 6 and y < 197


def scan_rows(folder, count):
    """Use a sweep only when its manifest corresponds to the loaded PNGs."""
    path = folder / "scan.json"
    if not path.exists():
        return ()
    info = json.loads(path.read_text(encoding="utf-8"))
    tiles = info.get("tiles") if isinstance(info, dict) else None
    if not isinstance(tiles, list) or len(tiles) != count:
        raise ValueError("Danh sách ảnh trong scan.json không khớp với lần quét.")
    rows = []
    for i, item in enumerate(tiles):
        if not isinstance(item, dict) or item.get("file") != f"tile_{i:03d}.png":
            raise ValueError("Sai thứ tự hoặc thiếu ảnh trong lần quét.")
        row = item.get("row")
        allowed = (rows[-1], rows[-1] + 1) if rows else (0,)
        if type(row) is not int or row not in allowed:
            raise ValueError("Sai thứ tự hàng trong scan.json.")
        rows.append(row)
    return tuple(rows)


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
        self.step = "opening"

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

    def stable(self, opening=False):
        prev = None
        last_thumb = None
        count = 0
        missing_thumb = 0
        for _ in range(36):
            self.guard(0.12)
            frame = normalized(self.capture())
            thumb = slider(frame) if frame is not None else None
            if thumb is None:
                if frame is not None:
                    missing_thumb += 1
                if not opening:
                    if frame is not None:
                        raise RuntimeError(
                            "Không đọc được thanh zoom bên trái. Đã dừng kéo."
                        )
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
            if count >= 3:
                if self.zoom is not None and abs(thumb - self.zoom) > 3:
                    raise RuntimeError("Zoom đã thay đổi khi quét.")
                return frame
        if missing_thumb >= 3:
            raise RuntimeError(
                "Đã thấy bản đồ M nhưng không đọc được mức zoom. Để thanh zoom bên trái hiển thị trọn vẹn rồi thử lại."
            )
        raise RuntimeError(
            "Không thấy bản đồ M ổn định. Mở M ở 16:9, zoom tối đa rồi quét lại."
        )

    def cursor(self, x, y):
        self.guard()
        box = self.box
        self.device.cursor(
            box["left"] + round(x * box["width"] / 960),
            box["top"] + round(y * box["height"] / 540),
        )

    def prepare_mouse(self, frame, start):
        if self.device.down("mouse_left") or self.device.down("mouse_right"):
            raise RuntimeError("Hãy nhả các nút chuột trước khi quét.")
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
        if self.device.down("mouse_left") or self.device.down("mouse_right"):
            raise RuntimeError("Hãy nhả các nút chuột trước khi quét.")
        self.guard()

    def drag(self, frame, start, delta):
        self.step = "position"
        self.prepare_mouse(frame, start)
        late = None
        self.step = "press"
        self.device.key("mouse_left", True)
        try:
            self.guard(0.05)
            for i in range(1, 19):
                self.step = f"drag_{i}"
                t = i / 18
                ratio = t * t * (3 - 2 * t)
                self.cursor(start[0] + delta[0] * ratio, start[1] + delta[1] * ratio)
                self.guard(0.018)
                if i in (6, 12):
                    current = normalized(self.capture())
                    if current is None:
                        raise RuntimeError("Mất bản đồ M. Đã dừng kéo.")
                    thumb = slider(current)
                    if thumb is None:
                        raise RuntimeError(
                            "Không đọc được thanh zoom bên trái. Đã dừng kéo."
                        )
                    if self.zoom is not None and abs(thumb - self.zoom) > 3:
                        raise RuntimeError("Zoom đã thay đổi khi quét.")
                    if i == 12:
                        late = thumbnail(current)
            self.guard(0.1)
        finally:
            self.device.key("mouse_left", False)
        self.step = "settle"
        self.guard(0.22)
        new = self.stable()
        # If terrain already stopped at 3/4 of the drag, the pointer moved
        # through the remaining distance without the map following it.
        clamped = (
            late is not None
            and cv.absdiff(thumbnail(frame), late).mean() > 6
            and cv.absdiff(late, thumbnail(new)).mean() < 1.5
        )
        return new, clamped

    def save_tile(self, frame, row):
        self.step = "save_tile"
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
        # Confirm a stationary frame by observing again, never by dragging twice.
        target = (245, 135)[axis]
        step = self.steps[axis] * sign
        delta = (step, 0) if axis == 0 else (0, step)
        start = (480 - delta[0] // 2, 220 - delta[1] // 2)
        new, clamped = self.drag(frame, start, delta)
        distance = movement(frame, new, axis, sign)
        if distance == 0:
            new = self.stable()
            distance = movement(frame, new, axis, sign)
        if distance is None:
            raise RuntimeError(
                "Không xác nhận được hướng kéo. Thử giảm zoom hoặc bổ sung góc thủ công."
            )
        if distance > target * 1.45:
            raise RuntimeError("Bản đồ trượt quá xa. Giảm zoom và thử lại.")
        if not clamped and distance > target * 0.7:
            self.steps[axis] = int(
                np.clip(abs(step) * target / distance, 60, (340, 200)[axis])
            )
        return new, distance > 0, clamped

    def sweep(self, frame):
        for axis in (0, 1):
            self.progress("Đang tìm mép trái…" if not axis else "Đang tìm mép trên…")
            for _ in range(20):
                frame, moved, clamped = self.advance(frame, axis, 1)
                if not moved or clamped:
                    break
            else:
                raise RuntimeError("Chưa tìm được mép bản đồ sau 20 lần kéo.")
        direction = -1
        row = 0
        row_start = 0
        last_start = None
        bottom = False
        while True:
            self.save_tile(frame, row)
            while True:
                if (
                    last_start is not None
                    and len(self.tiles) - row_start >= max(2, row_start - last_start)
                    and same_edge(self.tiles[last_start], frame)
                ):
                    break
                frame, moved, clamped = self.advance(frame, 0, direction)
                if not moved:
                    break
                self.save_tile(frame, row)
                if clamped:
                    break
            if bottom:
                break
            frame, moved, bottom = self.advance(frame, 1, -1)
            if not moved:
                break
            row += 1
            last_start, row_start = row_start, len(self.tiles)
            direction *= -1
        if len(self.tiles) == 1:
            raise RuntimeError(
                "Không thấy bản đồ dịch chuyển. Kiểm tra thao tác kéo chuột trái."
            )

    def run(self):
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
            self.progress("Đang kiểm tra bản đồ M và mức zoom bạn đã chọn…")
            frame = self.stable(opening=True)
            self.zoom = slider(frame)
            self.progress("Đã nhận bản đồ M. Đang chuẩn bị kéo…")
            self.folder = SCANS / (
                datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:6]
            )
            self.folder.mkdir(parents=True)
            status = "interrupted"
            error = ""
            try:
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
                    "phase": "sweep",
                    "step": self.step,
                    "error": error,
                    "zoom_mode": "manual",
                    "size": [self.box["width"], self.box["height"]],
                }
                (self.folder / "scan.json").write_text(
                    json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
                )
