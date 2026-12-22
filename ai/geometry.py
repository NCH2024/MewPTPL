"""Shared geometry for training boxes and projecting detections to the source RGB frame."""

from dataclasses import dataclass

import cv2 as cv


@dataclass(frozen=True)
class Letterbox:
    size: tuple
    width: int
    height: int
    left: int
    top: int

    @classmethod
    def fit(cls, shape, size=(448, 256)):
        h, w = shape[:2]
        width, height = size
        scale = min(width / w, height / h)
        u, v = max(1, round(w * scale)), max(1, round(h * scale))
        return cls(size, u, v, (width - u) // 2, (height - v) // 2)

    def apply(self, rgb):
        w, h = self.size
        resized = cv.resize(rgb, (self.width, self.height), interpolation=cv.INTER_AREA)
        return cv.copyMakeBorder(
            resized,
            self.top,
            h - self.top - self.height,
            self.left,
            w - self.left - self.width,
            cv.BORDER_CONSTANT,
            value=(114, 114, 114),
        )

    def project(self, bounds):
        x, y, u, v = bounds
        w, h = self.size
        return (
            (x * self.width + self.left) / w,
            (y * self.height + self.top) / h,
            (u * self.width + self.left) / w,
            (v * self.height + self.top) / h,
        )

    def restore(self, bounds):
        x, y, u, v = bounds
        w, h = self.size
        l = max(0, (x * w - self.left) / self.width)
        t = max(0, (y * h - self.top) / self.height)
        r = min(1, (u * w - self.left) / self.width)
        b = min(1, (v * h - self.top) / self.height)
        if r <= l or b <= t:
            return None
        return l, t, r, b
