"""Local appearance matching. Boxes are observations, never controller inputs."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from ai.dataset import MEAN, STD
from ai.inference import session
from config.preferences import DATA
from safety.planet import normalized

TEMPLATES = DATA / "overlay"
SIZE = (320, 180)
# Round tool badges share a bright rim. Furniture can resemble a tree base.
STRICT = {
    "HUD Tay không": 0.95,
    "Ghế": 0.92,
    "Bàn": 0.92,
    "Tủ sách": 0.92,
    "Cây hoa": 0.89,
}


@dataclass(frozen=True)
class Box:
    label: str
    bounds: tuple  # normalized left, top, right, bottom
    score: float


def overlap(a, b):
    x, y, u, v = a
    l, t, r, d = b
    intersection = max(0, min(r, u) - max(x, l)) * max(0, min(d, v) - max(y, t))
    return intersection / min((u - x) * (v - y), (r - l) * (d - t))


def suppress(boxes):
    kept = []
    for item in sorted(boxes, key=lambda b: -b.score):
        if all(overlap(item.bounds, other.bounds) < 0.48 for other in kept):
            kept.append(item)
        if len(kept) >= 10:
            break
    return tuple(kept)


def decode_regions(labels, maps):
    """Keep separate classes even when a player stands in a flower bed."""
    if maps.shape != (len(labels), 32, 56) or not np.isfinite(maps).all():
        raise ValueError("Đầu ra nhận diện không hợp lệ")
    found = []
    for label, mask in zip(labels, maps):
        # Adjacent trunks often touch at the edges of the coarse training boxes.
        # Find their cores first, then restore a margin on each side.
        trunk = label == "Thân cây"
        cutoff = 0.91 if label == "Luống hoa" else 0.80
        binary = (mask >= cutoff).astype(np.uint8)
        if trunk:
            _, groups, sizes, _ = cv.connectedComponentsWithStats(
                binary, connectivity=4
            )
            wide = sizes[:, cv.CC_STAT_WIDTH][groups] >= 11
            binary[wide & (mask < 0.985)] = 0
        _, ids, stats, _ = cv.connectedComponentsWithStats(binary, connectivity=4)
        candidates = []
        for index, (x, y, w, h, n) in enumerate(stats[1:].tolist(), 1):
            if n < 7 or w < 2 or h < 3 or n < 0.36 * w * h:
                continue
            component = ids == index
            values = mask[component]
            peak = values.max()
            if peak < 0.975:
                continue
            if label == "Nhân vật":
                if h < 5 or w > 15 or w > h or n < 14:
                    continue
            elif label == "Luống hoa":
                if n < 18 or w < 5 or y + h < 9 or peak < 0.998:
                    continue
            elif label in ("Tre", "Xương rồng"):
                if h < 9 or w > 0.8 * h or peak < 0.999:
                    continue
            elif trunk and (h < 4 or w > 1.3 * h or w > 16 or y >= 25):
                continue
            pad = 1 if trunk and (wide[component].any() or w <= 5) else 0
            bounds = (
                max(0, x - pad) / 56,
                max(0, y - pad) / 32,
                min(56, x + w + pad) / 56,
                min(32, y + h + pad) / 32,
            )
            candidates.append((n, Box(label, bounds, float(values.mean()))))
        if label == "Nhân vật" and candidates:
            found.append(max(candidates, key=lambda pair: pair[0] * pair[1].score)[1])
        else:
            found.extend(box for _, box in candidates)
    return sorted(found, key=lambda b: -b.score)


class RegionModel:
    def __init__(self, folder):
        meta = json.loads((folder / "objects.json").read_text(encoding="utf8"))
        self.labels = meta["labels"]
        if (
            meta["size"] != [448, 256]
            or not isinstance(self.labels, list)
            or not self.labels
            or not all(
                isinstance(s, str) and s and not s.startswith("HUD ")
                for s in self.labels
            )
            or len(set(self.labels)) != len(self.labels)
        ):
            raise ValueError("Cấu hình nhận diện không tương thích")
        self.net = session(folder / "objects.onnx")

    def detect(self, rgb):
        image = cv.resize(rgb, (448, 256), interpolation=cv.INTER_AREA)
        tensor = (image.astype(np.float32) / 255 - MEAN) / STD
        maps = self.net.run(["regions"], {"frames": tensor.transpose(2, 0, 1)[None]})[0]
        return decode_regions(self.labels, maps[0])


class Detector:
    """Learned regions for gameplay and template matching for icons and extra classes."""

    def __init__(self, root: Path = TEMPLATES):
        folder = root / "regions"
        self.regions = None
        replaced = set()
        if (folder / "objects.onnx").exists() or (folder / "objects.json").exists():
            self.regions = RegionModel(folder)
            replaced.update(self.regions.labels)
            if "Luống hoa" in replaced:
                replaced.update(("Hoa", "Hướng dương"))
        self.patterns = []
        self.names = []
        paths = (
            p for p in sorted(root.glob("*/*.png")) if p.parent.name not in replaced
        )
        for path in list(paths)[:48]:
            with Image.open(path) as image:
                if not (16 <= image.width <= 600 and 12 <= image.height <= 450):
                    continue
                rgb = np.asarray(image.convert("RGB"))
            label = path.parent.name
            hud = label.startswith("HUD ")
            if label == "HUD Tên" and rgb.shape[0] <= 32:
                mask = self.letters(rgb)
                if mask.std() > 20:
                    self.names.append(mask)
                continue
            for scale in (1 / 3,) if hud else (1 / 3, 0.26):
                patch = cv.resize(
                    rgb, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA
                )
                gray = cv.cvtColor(patch, cv.COLOR_RGB2GRAY)
                if gray.std() >= 9:
                    self.patterns.append((label, gray, patch, hud))

        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="labels")

    def close(self):
        self.pool.shutdown()

    @staticmethod
    def letters(rgb):
        # Preserve thin pale-yellow strokes when lighting changes behind them.
        return cv.inRange(rgb, (207, 189, 95), (255, 255, 212))

    def match_names(self, rgb):
        if not self.names:
            return []
        frame = cv.resize(rgb, (960, 540), interpolation=cv.INTER_AREA)
        mask = self.letters(frame[54:444, 192:768])
        found = []
        for template in self.names:
            h, w = template.shape
            if w > mask.shape[1]:
                continue
            scores = cv.matchTemplate(mask, template, cv.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv.minMaxLoc(scores)
            if score >= 0.68:
                x += 192
                y += 54
                found.append(
                    Box(
                        "HUD Tên",
                        (x / 960, y / 540, (x + w) / 960, (y + h) / 540),
                        score,
                    )
                )
        return found

    def detect(self, rgb):
        small = cv.resize(rgb, SIZE, interpolation=cv.INTER_AREA)
        gray = cv.cvtColor(small, cv.COLOR_RGB2GRAY)
        if normalized(rgb) is not None:
            return ()
        width, height = SIZE

        def search(pattern):
            label, template, color, hud = pattern
            boxes = []
            th, tw = template.shape
            # Keep world objects away from the menu bars.
            top, bottom = (0, height) if hud else (17, 164)
            if th > bottom - top or tw > width:
                return boxes
            scores = cv.matchTemplate(gray[top:bottom], template, cv.TM_CCOEFF_NORMED)
            cutoff = (
                0.84
                if hud or label in {"Mảnh gỗ", "Khúc gỗ", "Bóng cá"}
                else (0.82 if tw * th < 160 else 0.76)
            )
            cutoff = STRICT.get(label, cutoff)
            for _ in range(4):
                _, score, _, (x, y) = cv.minMaxLoc(scores)
                if score < cutoff:
                    break
                scores[
                    max(0, y - th // 2) : y + th // 2 + 1,
                    max(0, x - tw // 2) : x + tw // 2 + 1,
                ] = -1
                y += top
                patch = small[y : y + th, x : x + tw]
                if label == "Tre" and cv.mean(patch)[1] < cv.mean(patch)[0]:
                    continue
                diff = cv.absdiff(patch, color)
                if diff.mean() > 34 or max(diff.mean(axis=(0, 1))) > 52:
                    continue
                bounds = (x / width, y / height, (x + tw) / width, (y + th) / height)
                boxes.append(Box(label, bounds, score))
            return boxes

        groups = self.pool.map(search, self.patterns)
        objects = self.regions.detect(rgb) if self.regions and gray.std() >= 3 else []
        matches = self.match_names(rgb) + [b for group in groups for b in group]
        if not self.regions:
            return suppress(matches)
        hud = suppress([b for b in matches if b.label.startswith("HUD ")])
        extras = suppress(
            [b for b in matches if not b.label.startswith("HUD ") and b.score >= 0.84]
        )
        important = [b for b in hud if b.label == "HUD Nhặt"]
        other = []
        seen = {"HUD Nhặt", "HUD Ba lô", "HUD Nhiệm vụ"}
        for b in hud:
            if b.label not in seen:
                other.append(b)
                seen.add(b.label)
        return tuple((important + objects + list(extras) + other)[:10])
