import cv2
import numpy as np


class StuckDetector:
    """Compare two observations only across uninterrupted commanded motion."""

    def __init__(self, interval=1.0, threshold=0.02, pixel=12, ignore=()):
        self.interval, self.threshold, self.pixel = interval, threshold, pixel
        self.mask = np.zeros((90, 160), bool)
        self.mask[10:78, 12:148] = True
        for box in ignore:
            if box:
                x, y, u, v = np.rint(np.array(box) * [160, 90, 160, 90]).astype(int)
                self.mask[y:v, x:u] = False
        if self.mask.sum() < 400:
            raise ValueError("Không đủ vùng cảnh để phát hiện kẹt")
        self.reset()

    def reset(self):
        self.previous = None
        self.ratio = None

    def update(self, rgb, now, moving):
        if not moving:
            self.reset()
            return False
        if (
            self.previous is not None
            and now - self.when < self.interval
            and rgb.shape == self.shape
        ):
            return False
        small = cv2.resize(rgb, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
        if self.previous is not None and rgb.shape == self.shape:
            diff = cv2.absdiff(gray, self.previous)
            self.ratio = float(np.mean(diff[self.mask] > self.pixel))
        else:
            self.ratio = None
        self.when, self.previous, self.shape = now, gray, rgb.shape
        return self.ratio is not None and self.ratio < self.threshold
