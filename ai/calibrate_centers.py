"""Fit score cutoffs using sessions reserved from the learning pool."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ai.dataset import is_holdout
from ai.evaluate_regions import match, metrics
from config.settings import ROOT
from overlay.centers import CenterDetector, decode
from overlay.render import rectangles


def calibrate(folder, validation):
    manifest = folder / "perception.json"
    info = json.loads(manifest.read_text(encoding="utf8"))
    rows = json.loads(validation.read_text(encoding="utf8"))
    if not rows or not info.get("training_sessions") or "thresholds" in info:
        raise ValueError(
            "Cần mô hình mới có thông tin phiên học và tập hiệu chỉnh riêng"
        )
    detector = CenterDetector(folder)
    grid = [
        0.05,
        0.075,
        0.10,
        0.125,
        0.15,
        0.175,
        0.20,
        0.225,
        0.25,
        0.275,
        0.30,
        0.325,
        0.35,
        0.4,
        0.45,
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
    ]
    counts = {k: {c: [0, 0, 0] for c in grid} for k in detector.labels}
    seen = set()
    sessions = set()
    try:
        for row in rows:
            path = (ROOT / row["image"]).resolve()
            if (
                path.parent.parent != ROOT.resolve()
                or path in seen
                or is_holdout(path.parent)
                or path.parent.name in info["training_sessions"]
            ):
                raise ValueError("Phiên trùng, được khóa hoặc ngoài thư mục dữ liệu")
            seen.add(path)
            sessions.add(path.parent.name)
            with Image.open(path) as im:
                rgb = np.asarray(im.convert("RGB"))
            heat, reg, layout, _ = detector.features(rgb)
            for k, label in enumerate(detector.labels):
                truth = [b[1:] for b in row["boxes"] if b[0] == k]
                proposals = decode(
                    [label], heat[k : k + 1], reg[4 * k : 4 * k + 4], layout, grid[0]
                )
                rects = rectangles(proposals, (320, 180))
                for cutoff, nums in counts[label].items():
                    boxes = [r for r, b in zip(rects, proposals) if b.score >= cutoff]
                    nums[0] += len(match(truth, boxes))
                    nums[1] += len(boxes)
                    nums[2] += len(truth)
    finally:
        detector.close()
    thresholds = {}
    for label, values in counts.items():
        if values[grid[0]][2] < 10:
            continue
        score, cut = max((metrics(*nums)["f1"], c) for c, nums in values.items())
        if score > 0:
            thresholds[label] = cut
            print(label, cut, metrics(*values[cut]))
    info.update(thresholds=thresholds, calibration_sessions=sorted(sessions))
    manifest.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path)
    parser.add_argument("validation", type=Path)
    args = parser.parse_args()
    calibrate(args.candidate, args.validation)
