"""Register overlapping globe views in a shared, locally flattened coordinate system."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from PIL import Image

MAX_VIEWS = 144


@dataclass
class Atlas:
    image: Image.Image
    accepted: int
    total: int


def check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError("Đã hủy quét.")


def describe(image, mask):
    keys, desc = cv.SIFT_create().detectAndCompute(
        cv.cvtColor(image, cv.COLOR_RGB2GRAY), mask
    )
    if len(keys) < 14:
        return None
    idx = np.argsort([-k.response for k in keys])[:1100]
    desc = desc[idx]
    return np.float32([keys[i].pt for i in idx]), np.sqrt(
        desc / np.maximum(1, desc.sum(axis=1, keepdims=True))
    )


def match(a, b):
    if a is None or b is None:
        return
    pairs = cv.BFMatcher().knnMatch(a[1], b[1], k=2)
    good = [m for m, n in pairs if m.distance < 0.77 * n.distance]
    if len(good) < 14:
        return
    x = a[0][[m.queryIdx for m in good]]
    y = b[0][[m.trainIdx for m in good]]
    return x, y


def inliers(x, y):
    matrix, keep = cv.estimateAffinePartial2D(
        x, y, method=cv.RANSAC, ransacReprojThreshold=5
    )
    if matrix is None or keep.sum() < 14 or keep.mean() < 0.2:
        return
    if abs(1 - matrix[0, 0]) > 0.13 or abs(matrix[0, 1]) > 0.09:
        return
    x, y = x[keep.ravel() != 0], y[keep.ravel() != 0]
    if (
        len(np.unique(y.round(), axis=0)) < 11
        or cv.contourArea(cv.convexHull(x)) < 5000
    ):
        return
    return x, y


def basis(points):
    x, y = ((points - np.float32([480, 270])) / 200).T
    return np.stack([x * y, x * x, y * y, x**3, y**3, x * x * y, x * y * y], axis=1)


def fit_curve(matches):
    # Center each pair independently so its unknown pan cancels. A flat map
    # or too little evidence defaults to identity, even for a single image.
    rows, offsets = [], []
    for x, y in matches.values():
        delta = x - y
        if np.linalg.norm(np.median(delta, axis=0)) < 30:
            continue
        terms = basis(x) - basis(y)
        rows.append(terms - terms.mean(axis=0))
        offsets.append(delta.mean(axis=0) - delta)
    if len(rows) < 4:
        return np.zeros((7, 2), np.float32)
    a, b = np.vstack(rows), np.vstack(offsets)
    weights = np.ones((len(a), 1))
    for _ in range(5):
        coeff = np.linalg.solve(
            a.T @ (a * weights) + np.eye(7) * 0.1, a.T @ (b * weights)
        )
        errors = np.linalg.norm(a @ coeff - b, axis=1)
        weights = np.minimum(1, 3 / np.maximum(1, errors))[:, None] ** 2
    if np.max(abs(coeff)) > 25 or np.median(errors) >= np.median(
        np.linalg.norm(b, axis=1)
    ):
        return np.zeros((7, 2), np.float32)
    return coeff.astype(np.float32)


def inverse_map(coeff):
    # Invert on a coarse grid, then interpolate coordinates, not RGB pixels.
    yy, xx = np.mgrid[0:481:4, 0:961:4]
    dst = np.float32(np.column_stack([xx.ravel(), yy.ravel()])) + 1.5
    src = dst.copy()
    for _ in range(12):
        src = np.clip(dst - basis(src) @ coeff, [110, 0], [850, 480]).astype(np.float32)
    valid = np.linalg.norm(src + basis(src) @ coeff - dst, axis=1) < 1
    coords = cv.resize(src.reshape(*xx.shape, 2), (964, 484))
    coords[
        cv.resize(
            valid.astype("uint8").reshape(xx.shape),
            (964, 484),
            interpolation=cv.INTER_NEAREST,
        )
        == 0
    ] = -1
    return coords


def overlap_score(a, b, delta):
    # Reject look-alikes (e.g. a different row of trees) using the wider scene.
    x, y = np.rint(delta / 4).astype(int)
    h, w = a.shape[:2]
    u = a[max(0, -y) : min(h, h - y), max(0, -x) : min(w, w - x)]
    v = b[max(0, y) : min(h, h + y), max(0, x) : min(w, w + x)]
    ok = (u[:, :, 3] > 0) & (v[:, :, 3] > 0)
    if ok.sum() < 350:
        return 0
    u, v = u[ok, :3].astype(float), v[ok, :3].astype(float)
    u -= u.mean(axis=0)
    v -= v.mean(axis=0)
    return (u * v).mean() / max(1, np.sqrt((u * u).mean() * (v * v).mean()))


def solve(edges):
    ids = sorted({i for pair in edges for i in pair})
    index = {i: k for k, i in enumerate(ids)}
    a = np.zeros((len(edges), len(ids)))
    for k, (i, j) in enumerate(edges):
        a[k, index[i]], a[k, index[j]] = 1, -1
    delta = np.array([d for d, _ in edges.values()])
    base = np.array([weight for _, weight in edges.values()])[:, None]
    weights = base
    for _ in range(8):
        poses = np.linalg.lstsq(a * weights, delta * weights, rcond=None)[0]
        errors = np.linalg.norm(a @ poses - delta, axis=1)
        weights = base * np.minimum(1, 5 / np.maximum(1, errors))[:, None]
    return dict(zip(ids, poses)), errors


def candidate(x, y, coeff, a, b):
    # Multiple repeated crops can win RANSAC. Test several translation peaks
    # after flattening, and independently verify both color and local detail.
    diff = y + basis(y) @ coeff - x - basis(x) @ coeff
    bins, counts = np.unique(np.rint(diff / 10), axis=0, return_counts=True)
    best = 0
    result = None
    for peak in bins[np.argsort(-counts)[:6]] * 10:
        near = np.linalg.norm(diff - peak, axis=1) < 9
        if near.sum() < 8:
            continue
        d = np.median(diff[near], axis=0)
        near = np.linalg.norm(diff - d, axis=1) < 6
        count = near.sum()
        if count < 8 or cv.contourArea(cv.convexHull(x[near])) < 2000:
            continue
        detail = overlap_score(a[1], b[1], d)
        if detail < 0.39 or detail < best:
            continue
        color = overlap_score(a[0], b[0], d)
        if color >= 0.49:
            best = detail
            result = d, detail * np.sqrt(min(120, count))
    return result


def sweep_neighbors(rows):
    # Coordinates only guide the candidate search. Never assume a constant
    # physical step: the last drag can be much shorter than a full step.
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row, []).append(i)
    return {
        i: column
        for row, indices in groups.items()
        for column, i in enumerate(indices[::-1] if row % 2 else indices)
    }


def axis_match(a, b, axis, sign, cancel):
    """Recover adjacent low-feature coastline tiles using actual overlap."""
    best = None
    peak = 0.55
    for pixels in range(4, (360, 204)[axis] + 1, 4):
        check_cancel(cancel)
        delta = np.zeros(2)
        delta[axis] = sign * pixels
        score = overlap_score(a[1], b[1], delta)
        if score > peak and overlap_score(a[0], b[0], delta) >= 0.5:
            peak = score
            best = delta, score * 3
    return best


def positions(matches, coeff, small, cancel, rows=()):
    edges = {}
    for (i, j), (x, y) in matches.items():
        check_cancel(cancel)
        edge = candidate(x, y, coeff, small[i], small[j])
        if edge is not None:
            if i < len(rows):
                (dx, dy), _ = edge
                if rows[i] == rows[j]:
                    if abs(dy) > 6 or dx * (-1 if rows[i] % 2 else 1) <= 0:
                        continue
                elif (
                    dy <= 0
                    or dy > 210 * (rows[i] - rows[j])
                    or (i == j + 1 and abs(dx) > 6)
                ):
                    continue
            edges[i, j] = edge
    for i in range(1, len(rows)):
        if (i, i - 1) in edges:
            continue
        vertical = rows[i] != rows[i - 1]
        sign = 1 if vertical or rows[i] % 2 == 0 else -1
        recovered = axis_match(small[i], small[i - 1], int(vertical), sign, cancel)
        if recovered is not None:
            edges[i, i - 1] = recovered
    if not edges:
        raise ValueError("Không ghép được. Cần ảnh cùng zoom có nhiều địa hình chung.")
    _, errors = solve(edges)
    keep = {pair: edges[pair] for pair, err in zip(edges, errors) if err <= 12}
    groups = [{i} for i in range(len(small))]
    for i, j in keep:
        group = groups[i] | groups[j]
        for k in group:
            groups[k] = group
    best = max(groups, key=len)
    if len(best) < 2:
        raise ValueError("Các góc không khớp nhất quán. Hãy thêm góc trung gian.")
    return solve({p: v for p, v in keep.items() if p[0] in best})[0]


def compose(shots, masks, cancel, progress, rows=()):
    descriptors = []
    matches = {}
    columns = sweep_neighbors(rows)
    for i, (shot, mask) in enumerate(zip(shots, masks)):
        check_cancel(cancel)
        if progress:
            progress(f"Đối chiếu địa hình · góc {i + 1}/{len(shots)}")
        desc = describe(shot, mask)
        for j, other in enumerate(descriptors):
            check_cancel(cancel)
            if i < len(rows) and (
                rows[i] - rows[j] > 2
                or (abs(columns[i] - columns[j]) > 1 and i != j + 1)
            ):
                continue
            pair = match(desc, other)
            if pair is not None:
                matches[i, j] = pair
        descriptors.append(desc)
    if progress:
        progress("Hiệu chỉnh độ cong và kiểm tra đường nối…")
    reliable = {}
    for key, pair in matches.items():
        check_cancel(cancel)
        filtered = inliers(*pair)
        if filtered is not None:
            reliable[key] = filtered
    coeff = fit_curve(reliable)
    coords = inverse_map(coeff)
    small = []
    for shot, mask in zip(shots, masks):
        check_cancel(cancel)
        resized = cv.remap(
            np.dstack([shot, mask]), coords[2::4, 2::4], None, cv.INTER_LINEAR
        )
        color = cv.GaussianBlur(resized, (5, 5), 1)
        rgb = color[:, :, :3].astype(np.float32)
        detail = rgb - cv.GaussianBlur(rgb, (11, 11), 2)
        small.append((color, np.dstack([detail, color[:, :, 3]])))
    poses = positions(matches, coeff, small, cancel, rows)
    low = np.min(list(poses.values()), axis=0)
    offsets = {i: np.rint(p - low).astype(int) for i, p in poses.items()}
    height, width = coords.shape[:2]
    w, h = np.max(list(offsets.values()), axis=0) + [width, height]
    if max(w, h) > 4608:
        raise ValueError(
            "Bản đồ quá rộng. Kiểm tra mức zoom hoặc quét nhiều vùng nhỏ hơn."
        )
    canvas = np.zeros((h, w, 4), np.uint8)
    confidence = np.zeros((h, w), np.float32)
    for i, (x, y) in offsets.items():
        check_cancel(cancel)
        layer = cv.remap(np.dstack([shots[i], masks[i]]), coords, None, cv.INTER_LINEAR)
        # Favor the center of each patch. Leave unseen terrain transparent.
        alpha = (layer[:, :, 3] == 255).astype("uint8")
        score = cv.distanceTransform(alpha, cv.DIST_L2, 3)
        score *= np.exp(
            -(((coords[:, :, 0] - 480) / 185) ** 2)
            - ((coords[:, :, 1] - 245) / 170) ** 2
        )
        old = confidence[y : y + height, x : x + width]
        valid = score > old
        canvas[y : y + height, x : x + width][valid] = layer[valid]
        old[valid] = score[valid]
    result = Image.fromarray(canvas)
    return Atlas(result.crop(result.getbbox()), len(poses), len(shots))
