"""Offline detector for evaluating a candidate without swapping desktop weights."""

import json

import cv2 as cv
import numpy as np

from ai.dataset import MEAN, STD
from ai.geometry import Letterbox
from ai.inference import session
from overlay.detection import Box
from overlay.tracking import box_iou


def decode(labels, logits, regression, layout, threshold=0.35):
    h, w = 72, 128
    if (
        logits.shape != (len(labels), h, w)
        or regression.shape != (4 * len(labels), h, w)
        or not np.isfinite(logits).all()
        or not np.isfinite(regression).all()
    ):
        raise ValueError("Đầu ra tâm hoặc khung không hợp lệ")
    scores = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
    result = []
    for k, (label, heat) in enumerate(zip(labels, scores)):
        cutoff = (
            threshold.get(label, 0.35) if isinstance(threshold, dict) else threshold
        )
        points = np.argwhere(
            (heat >= cutoff) & (heat == cv.dilate(heat, np.ones((3, 3), np.uint8)))
        )
        kept = []
        for j, i in sorted(points, key=lambda p: -heat[tuple(p)])[:64]:
            score = float(heat[j, i])
            if kept and label == "Nhân vật" and score < 0.85:
                break
            raw = regression[k * 4 : k * 4 + 4, j, i]
            u, v = np.exp(np.clip(raw[:2], -6, 5)) * 0.5
            x, y = np.clip(raw[2:], 0, 1) + (i, j)
            bounds = layout.restore(
                ((x - u) / w, (y - v) / h, (x + u) / w, (y + v) / h)
            )
            if bounds and all(box_iou(bounds, b.bounds) < 0.45 for b in kept):
                kept.append(Box(label, bounds, score))
        result.extend(kept)
    return tuple(sorted(result, key=lambda b: -b.score)[:32])


class CenterDetector:
    def __init__(self, folder, cuda=False):
        meta = json.loads((folder / "perception.json").read_text(encoding="utf8"))
        if (
            meta["size"] != [512, 288]
            or meta["preprocess"] != "letterbox"
            or not meta["pilot"]
        ):
            raise ValueError("Cấu hình thử nghiệm không tương thích")
        self.labels = meta["labels"]
        self.used_sessions = set(meta.get("training_sessions", ())) | set(
            meta.get("calibration_sessions", ())
        )
        self.thresholds = meta.get("thresholds", {})
        self.net = session(folder / "perception.onnx", cuda)

    def features(self, rgb):
        layout = Letterbox.fit(rgb.shape, (512, 288))
        pixels = layout.apply(rgb).astype(np.float32) / 255
        frame = ((pixels - MEAN) / STD).transpose(2, 0, 1)[None]
        # Unsupervised scene/HUD heads must never drive decisions.
        heat, reg, features = self.net.run(
            ["centers", "boxes", "features"], {"frames": frame}
        )
        return heat[0], reg[0], layout, features[0]

    def observe(self, rgb):
        heat, reg, layout, vector = self.features(rgb)
        return decode(self.labels, heat, reg, layout, self.thresholds), vector

    def detect(self, rgb):
        return self.observe(rgb)[0]

    def close(self):
        self.net = None
