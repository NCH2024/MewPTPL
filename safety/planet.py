"""Read Petit Planet's M screen. Positions are observations, never dead reckoning."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from PIL import Image


def normalized(rgb):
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
        self.ref = features(np.asarray(image.convert("RGB")), self.mask)

    def locate(self, frame):
        point = player(frame)
        if not point:
            return None
        matrix = register(features(frame, terrain_mask(point)), self.ref)
        if matrix is None:
            return None
        x, y = matrix @ [*point, 1]
        h, w = self.mask.shape
        if not (0 <= x < w and 0 <= y < h and self.mask[int(y), int(x)]):
            return None
        return float(x), float(y)


@dataclass
class Atlas:
    image: Image.Image
    accepted: int
    total: int


def stitch(shots, cancel=None):
    """Compose overlapping views. Retain alpha for unknown ground, including holes."""
    if not shots:
        raise ValueError(
            "Chưa tìm thấy ảnh M ổn định. Mở M, giữ nguyên zoom và đứng yên 2 giây."
        )
    if len(shots) > 32:
        raise ValueError("Quá 32 góc bản đồ. Chọn một phiên ngắn hơn.")
    layers = []
    for shot in shots:
        if cancel and cancel.is_set():
            raise InterruptedError("Đã hủy quét.")
        mask = terrain_mask(player(shot))
        layers.append((shot, mask, features(shot, mask)))
    poses = {}
    remaining = set(range(len(layers)))
    while len(remaining) > len(poses):
        seed = max(remaining, key=lambda i: len(layers[i][2][0]))
        remaining.remove(seed)
        group = {seed: np.eye(3)}
        queue = [seed]
        for i in queue:
            for j in sorted(remaining):
                if cancel and cancel.is_set():
                    raise InterruptedError("Đã hủy quét.")
                matrix = register(layers[j][2], layers[i][2])
                if matrix is not None:
                    group[j] = group[i] @ np.vstack([matrix, [0, 0, 1]])
                    queue.append(j)
                    remaining.remove(j)
        if len(group) > len(poses):
            poses = group
    if len(layers) > 1 and len(poses) == 1:
        raise ValueError("Không ghép được. Cần ảnh cùng zoom có nhiều địa hình chung.")
    corners = np.float64([[165, 55, 1], [810, 55, 1], [165, 430, 1], [810, 430, 1]])
    points = np.vstack([corners @ mat.T for mat in poses.values()])
    low = np.floor(points[:, :2].min(axis=0)).astype(int)
    w, h = (np.ceil(points[:, :2].max(axis=0)).astype(int) - low).tolist()
    if max(w, h) > 4096:
        raise ValueError("Bản đồ quá rộng. Thử lại với mức zoom đồng nhất.")
    canvas = np.zeros((h, w, 4), np.uint8)
    for i, pose in poses.items():
        shot, mask, _ = layers[i]
        matrix = pose[:2].copy()
        matrix[:, 2] -= low
        # Always prefer unobstructed terrain over a name tag or pointer.
        coverage = np.where(mask, 255, terrain_mask(None) // 2).astype(np.uint8)
        layer = cv.warpAffine(np.dstack([shot, coverage]), matrix, (w, h))
        valid = layer[:, :, 3] > canvas[:, :, 3]
        canvas[valid] = layer[valid]
    canvas[:, :, 3] = np.where(canvas[:, :, 3] >= 127, 255, 0)
    return Atlas(Image.fromarray(canvas), len(poses), len(layers))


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
                if len(views) > 32:
                    raise ValueError("Quá 32 góc. Hãy quét một phiên ngắn hơn.")
            last = small
    return [frame for _, frame in views]
