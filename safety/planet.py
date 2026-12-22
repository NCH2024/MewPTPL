"""Read Petit Planet's M screen. Positions are observations, never dead reckoning."""

import cv2 as cv
import numpy as np
from PIL import Image

from safety.atlas import MAX_VIEWS, Atlas, check_cancel, compose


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


def normalized(rgb):
    frame = map_controls(rgb)
    return frame if frame is not None and slider(frame) is not None else None


def map_controls(rgb):
    """Check the fixed buttons before testing the track, even at full zoom."""
    h, w = rgb.shape[:2]
    if abs(w / h - 16 / 9) > 0.04:
        return None
    frame = cv.resize(rgb, (960, 540), interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(frame, cv.COLOR_RGB2GRAY)

    # The zoom controls and close button stay fixed even while the globe pans.
    def light(x, y):
        return np.count_nonzero(gray[y - 8 : y + 8, x - 8 : x + 8] > 203)

    if (
        62 <= light(35, 167) <= 145
        and 22 <= light(35, 328) <= 75
        and light(917, 31) > 150
        # The minus sign is a horizontal stroke on a dark circular button.
        # Watering controls can match all three bright counts and the gold thumb.
        and (gray[320:336, 27:43] > 203).sum(axis=1).max() >= 9
        and np.median(gray[317:339, 24:46]) < 140
    ):
        return frame
    return None


def player(frame):
    """Match a bright outlined name above a small orange pointer, in either direction."""
    gray = cv.cvtColor(frame, cv.COLOR_RGB2GRAY)
    hsv = cv.cvtColor(frame, cv.COLOR_RGB2HSV)
    detail = cv.morphologyEx(gray, cv.MORPH_TOPHAT, np.ones((5, 5), np.uint8))
    strokes = (detail > 45) & (gray > 195) & (frame[:, :, 2] > 110)
    joined = cv.dilate(strokes.astype("uint8"), np.ones((3, 6), np.uint8))
    matches = []
    for x, y, w, h, n in cv.connectedComponentsWithStats(joined)[2][1:]:
        if not (27 <= w <= 85 and 8 <= h <= 14 and n > 190):
            continue
        # Sand and paving can form bright strokes, but the label is off-white.
        colors = frame[y : y + h, x : x + w]
        if (
            np.count_nonzero((colors.min(axis=2) > 175) & (np.ptp(colors, axis=2) < 55))
            < 24
        ):
            continue
        u, v = int(x + w // 2), int(y + h // 2 + 21)
        if not (165 < u < 810 and 90 < v < 385):
            continue
        orange = cv.inRange(
            hsv[v - 20 : v + 21, u - 20 : u + 21], (4, 115, 167), (24, 255, 255)
        )
        blobs = cv.connectedComponentsWithStats(orange)[2][1:]
        if any(
            5 <= a <= 23 and 5 <= b <= 23 and 30 <= s <= 250 for _, _, a, b, s in blobs
        ):
            matches.append((u, v))
    return matches[0] if len(matches) == 1 else None


def terrain_mask(point):
    mask = np.zeros((540, 960), np.uint8)
    mask[55:370, 165:810] = 255
    mask[290:370, 165:275] = 0  # item notifications at bottom left
    mask[370:430, 360:790] = 255
    if point:
        x, y = point
        mask[y - 33 : y + 20, x - 48 : x + 48] = 0
    return mask


def features(rgb, mask):
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    kp, descriptors = cv.SIFT_create(nfeatures=4500).detectAndCompute(gray, mask)
    return np.float32([p.pt for p in kp]), descriptors


def register(src, dst):
    a, da = src
    b, db = dst
    if da is None or db is None or min(len(a), len(b)) < 24:
        return None
    pairs = cv.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in pairs if m.distance < 0.67 * n.distance]
    if len(good) < 24:
        return None
    x = np.float32([a[m.queryIdx] for m in good])
    y = np.float32([b[m.trainIdx] for m in good])
    mat, keep = cv.estimateAffinePartial2D(
        x, y, method=cv.RANSAC, ransacReprojThreshold=3
    )
    if mat is None or keep.sum() < 24 or keep.mean() < 0.26:
        return None
    hits = keep.ravel() != 0
    if len(np.unique(y[hits].round(), axis=0)) < 16:
        return None
    if cv.contourArea(cv.convexHull(x[hits])) < 4500:
        return None
    if not 0.82 <= np.linalg.norm(mat[:, 0]) <= 1.2 or mat[0, 0] < 0.8:
        return None
    return mat


class PlanetLocator:
    def __init__(self, image):
        self.mask = np.asarray(image.getchannel("A"))
        rgb = np.asarray(image.convert("RGB"))
        self.ref = features(rgb, self.mask)
        self.gray = cv.resize(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), None, fx=0.5, fy=0.5)

    def _terrain_offset(self, frame):
        """Low-feature coastlines at the saved zoom. Avoid curved outer edges."""
        patch = cv.resize(
            cv.cvtColor(frame[100:360, 280:680], cv.COLOR_RGB2GRAY), (200, 130)
        )
        h, w = patch.shape
        if self.gray.shape[0] < h or self.gray.shape[1] < w or patch.std() < 12:
            return None
        scores = cv.matchTemplate(self.gray, patch, cv.TM_CCOEFF_NORMED)
        _, best, _, (x, y) = cv.minMaxLoc(scores)
        scores[max(0, y - 18) : y + 19, max(0, x - 18) : x + 19] = 0
        if best < 0.92 or best - scores.max() < 0.05:
            return None
        if not self.mask[2 * y : 2 * (y + h), 2 * x : 2 * (x + w)].all():
            return None

        # Require independent detail on both sides, not just a similar horizon.
        def detail(img):
            return img.astype(np.float32) - cv.GaussianBlur(img, (19, 19), 4)

        a = detail(patch)
        b = detail(self.gray[y : y + h, x : x + w])
        for left in (0, w // 2):
            s = slice(left, left + w // 2)
            if (
                min(a[:, s].std(), b[:, s].std()) < 2
                or cv.matchTemplate(a[:, s], b[:, s], cv.TM_CCOEFF_NORMED)[0, 0] < 0.6
            ):
                return None
        return 2 * x - 280, 2 * y - 100

    def locate(self, frame):
        point = player(frame)
        if not point:
            return None
        matrix = register(features(frame, terrain_mask(point)), self.ref)
        if matrix is None:
            offset = self._terrain_offset(frame)
            if offset is None:
                return None
            x, y = point[0] + offset[0], point[1] + offset[1]
        else:
            x, y = matrix @ [*point, 1]
        h, w = self.mask.shape
        if not (0 <= x < w and 0 <= y < h and self.mask[int(y), int(x)]):
            return None
        return float(x), float(y)


def stitch(shots, cancel=None, progress=None, *, rows=()):
    """Build a draft in memory. Never modify the user's reference image."""
    if not len(shots):
        raise ValueError(
            "Chưa tìm thấy ảnh M ổn định. Mở M, giữ nguyên zoom và đứng yên 2 giây."
        )
    if len(shots) > MAX_VIEWS:
        raise ValueError(f"Quá {MAX_VIEWS} góc. Chọn phiên ngắn hơn.")
    masks = []
    for shot in shots:
        check_cancel(cancel)
        masks.append(terrain_mask(player(shot)))
    if len(shots) == 1:
        image = Image.fromarray(np.dstack([shots[0], terrain_mask(None)]))
        return Atlas(image.crop(image.getbbox()), 1, 1)
    return compose(shots, masks, cancel, progress, rows)


def scan(folders, cancel, progress):
    """Keep one stable view per pause. Old logs need no M key or input labels."""
    views = []
    for folder in folders:
        paths = sorted(folder.glob("*.jpg"))
        last = None
        for index in range(0, len(paths), 4):
            if cancel.is_set():
                raise InterruptedError("Đã hủy quét.")
            if index % 100 == 0:
                progress(
                    f"{folder.name[:15]} · {index}/{len(paths)} ảnh · {len(views)} góc"
                )
            data = np.frombuffer(paths[index].read_bytes(), dtype=np.uint8)
            bgr = cv.imdecode(data, cv.IMREAD_COLOR) if data.size else None
            frame = (
                normalized(cv.cvtColor(bgr, cv.COLOR_BGR2RGB))
                if bgr is not None
                else None
            )
            if frame is None:
                last = None
                continue
            small = cv.resize(
                frame[55:370, 165:810], (100, 50), interpolation=cv.INTER_AREA
            )
            if (
                last is not None
                and cv.absdiff(last, small).mean() < 5
                and all(cv.absdiff(old, small).mean() > 7 for old, _ in views)
            ):
                views.append((small, frame))
                if len(views) > MAX_VIEWS:
                    raise ValueError(
                        f"Quá {MAX_VIEWS} góc. Hãy quét một phiên ngắn hơn."
                    )
            last = small
    return [frame for _, frame in views]
