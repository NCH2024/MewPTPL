"""Map registration in reference pixels, independent of desktop DPI."""

import cv2
import numpy as np
from PIL import Image

from config.preferences import asset


def read_gray(name):
    with Image.open(asset(name)) as im:
        return np.asarray(im.convert("L"))


def crop(frame, roi):
    h, w = frame.shape[:2]
    x, y, u, v = np.rint(np.array(roi) * [w, h, w, h]).astype(int)
    return frame[y:v, x:u]


def peak(scene, template, unique=False):
    h, w = template.shape
    if min(h, w) < 5 or h > scene.shape[0] or w > scene.shape[1] or template.std() < 5:
        return 0.0, None
    heat = cv2.matchTemplate(scene, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(heat)
    if unique:
        heat[
            max(y - h // 2, 0) : y + h // 2 + 1, max(x - w // 2, 0) : x + w // 2 + 1
        ] = -1
        if heat.max() > score - 0.07:
            return 0.0, None
    return score, (x, y, w, h)


def features(gray):
    return cv2.ORB_create(
        nfeatures=1200, edgeThreshold=10, fastThreshold=10
    ).detectAndCompute(gray, None)


def transform(src, dst, minimum=12):
    """Only accept a well-supported similarity transform, not an arbitrary warp."""
    a, da = src
    b, db = dst
    if da is None or db is None or len(db) < 2:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for m, n in pairs if m.distance < 0.73 * n.distance]
    if len(good) < minimum or len({m.trainIdx for m in good}) < minimum:
        return None
    x = np.float32([a[m.queryIdx].pt for m in good])
    y = np.float32([b[m.trainIdx].pt for m in good])
    matrix, mask = cv2.estimateAffinePartial2D(
        x, y, method=cv2.RANSAC, ransacReprojThreshold=3
    )
    if matrix is None or mask.sum() < minimum or mask.mean() < 0.65:
        return None
    scale = np.linalg.norm(matrix[:, 0])
    if (
        not 0.25 <= scale <= 4
        or cv2.contourArea(cv2.convexHull(x[mask.ravel() > 0])) < 150
    ):
        return None
    return matrix


class Localizer:
    def __init__(self, reference, player, layout):
        self.reference, self.player, self.layout = reference, player, layout
        self.h, self.w = reference.shape
        self.keypoints = features(reference) if layout == "moving" else None

    def locate(self, mini):
        h, w = mini.shape
        if min(h, w) < 32 or mini.std() < 5:
            return None
        if self.layout == "fixed":
            if abs(w / h / (self.w / self.h) - 1) > 0.04:
                return None
            mini = cv2.resize(mini, (self.w, self.h))
            score, _ = peak(mini, self.reference)
            if score < 0.72:
                return None
        score, box = peak(mini, self.player, unique=True)
        if score < 0.82 or box is None:
            return None
        x, y, bw, bh = box
        pos = np.array([x + bw / 2, y + bh / 2, 1.0])
        if self.layout == "moving":
            masked = mini.copy()
            masked[y : y + bh, x : x + bw] = 0
            matrix = transform(features(masked), self.keypoints)
            if matrix is None:
                return None
            pos = matrix @ pos
        if 0 <= pos[0] < self.w and 0 <= pos[1] < self.h:
            return float(pos[0]), float(pos[1])
        return None
