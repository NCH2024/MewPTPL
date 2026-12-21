"""Local appearance matching. Boxes are observations, never controller inputs."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from config.preferences import DATA

TEMPLATES = DATA / "overlay"
SIZE = (320, 180)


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


class Detector:
    """Search at reduced resolution, then verify color agreement."""

    def __init__(self, root: Path = TEMPLATES):
        self.patterns = []
        for path in sorted(root.glob("*/*.png"))[:48]:
            with Image.open(path) as image:
                if not (16 <= image.width <= 600 and 12 <= image.height <= 450):
                    continue
                rgb = np.asarray(image.convert("RGB"))
            label = path.parent.name
            hud = label.startswith("HUD ")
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

    def detect(self, rgb):
        small = cv.resize(rgb, SIZE, interpolation=cv.INTER_AREA)
        gray = cv.cvtColor(small, cv.COLOR_RGB2GRAY)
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

        return suppress(
            [b for group in self.pool.map(search, self.patterns) for b in group]
        )
