"""Prepare a preview of protected geometry in a replacement M atlas."""

from copy import deepcopy

import cv2 as cv
import numpy as np

from safety.planet import features


def _describe(image):
    data = np.asarray(image.convert("RGBA"))
    points, desc = features(data, data[:, :, 3])
    if desc is None or len(points) < 32:
        raise ValueError("Bản đồ thiếu chi tiết để chuyển vùng an toàn.")
    return points, np.sqrt(desc / np.maximum(1, desc.sum(axis=1, keepdims=True)))


def _align(old, new):
    a, da = _describe(old)
    b, db = _describe(new)
    pairs = cv.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in pairs if m.distance < 0.72 * n.distance]
    error = "Hai bản đồ chưa khớp đủ rộng. Hãy chọn lần quét cùng hành tinh và đủ các vùng cũ."
    if len(good) < 32:
        raise ValueError(error)
    x = a[[m.queryIdx for m in good]]
    y = b[[m.trainIdx for m in good]]
    matrix, keep = cv.estimateAffinePartial2D(
        x, y, method=cv.RANSAC, ransacReprojThreshold=7
    )
    if matrix is None or keep.sum() < 32 or keep.mean() < 0.45:
        raise ValueError(error)
    # A zoom change is expected, large rotation or local-only overlap is not.
    if not 0.3 <= matrix[0, 0] <= 3 or abs(matrix[0, 1]) > 0.04 * matrix[0, 0]:
        raise ValueError(error)
    hits = keep.ravel() != 0
    for pts, image in ((x[hits], old), (y[hits], new)):
        if cv.contourArea(cv.convexHull(pts)) < 0.2 * image.width * image.height:
            raise ValueError(error)
    return matrix, x[hits]


def transfer(prefs, old, new):
    """Return an independent candidate. Never change the active map here."""
    if prefs.layout != "planet" or old is None or not prefs.reference:
        raise ValueError("Cần bản đồ M gốc để chuyển các vùng và mốc hiện tại.")
    result = deepcopy(prefs)
    if old == new:
        return result
    matrix, hits = _align(old, new)
    mask = np.asarray(new.getchannel("A"))

    def project(points):
        src = np.asarray(points) * old.size
        dst = src @ matrix[:, :2].T + matrix[:, 2]
        if np.any(dst < 0) or np.any(dst >= new.size):
            raise ValueError("Có vùng hoặc mốc nằm ngoài bản đồ mới. Hãy quét bổ sung.")
        for point in src:
            if np.min(np.linalg.norm(hits - point, axis=1)) > 0.1 * min(old.size):
                raise ValueError("Thiếu điểm khớp gần vùng hoặc mốc. Hãy quét bổ sung.")
        polygon = np.int32(dst)
        if len(points) > 1 and cv.contourArea(polygon) < 5:
            raise ValueError("Vùng quá nhỏ sau khi đổi bản đồ.")
        covered = np.zeros_like(mask)
        cv.fillPoly(covered, [polygon], 1)
        if np.any(mask[covered != 0] == 0):
            raise ValueError("Vùng hoặc mốc chạm phần chưa quét. Hãy bổ sung góc M.")
        return (dst / new.size).tolist()

    for zone in result.zones:
        zone["points"] = project(zone["points"])
    for marker in result.markers:
        if marker.get("anchor"):
            marker["anchor"] = project([marker["anchor"]])[0]
    result.validate()
    return result
