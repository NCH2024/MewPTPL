"""Score coarse gameplay boxes without a game, keyboard or controller."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ai.dataset import is_holdout
from config.settings import ROOT
from overlay.centers import CenterDetector
from overlay.detection import Detector
from overlay.render import Frame, draw, rectangles


def iou(a, b):
    l, t, r, s = a
    x, y, u, v = b
    inter = max(0, min(r, u) - max(l, x)) * max(0, min(s, v) - max(t, y))
    return inter / ((r - l) * (s - t) + (u - x) * (v - y) - inter)


def match(truth, predictions):
    """Predictions in descending score order. A label can match only once."""
    available = set(range(len(truth)))
    pairs = []
    for i, box in enumerate(predictions):
        best, j = max(((iou(box, truth[j]), j) for j in available), default=(0, None))
        if best >= 0.5:
            available.remove(j)
            pairs.append([i, j, round(best, 4)])
    return pairs


def metrics(tp, proposed, actual):
    return {
        "tp": tp,
        "fp": proposed - tp,
        "fn": actual - tp,
        "precision": tp / proposed if proposed else None,
        "recall": tp / actual if actual else None,
        "f1": 2 * tp / (proposed + actual) if proposed + actual else None,
    }


def evaluate(path, output, candidate=None, cuda=False, replace=()):
    items = json.loads(path.read_text(encoding="utf8"))
    output.mkdir(parents=True, exist_ok=True)
    if replace and not candidate:
        raise ValueError("Cần mô hình thử nghiệm để so sánh theo lớp")
    baseline = None
    if candidate:
        detector = CenterDetector(candidate, cuda)
    else:
        detector = Detector(cuda=True) if cuda else Detector()
    try:
        if candidate:
            labels = detector.labels
            if replace:
                baseline = Detector(cuda=cuda)
                if (
                    not baseline.regions
                    or labels != baseline.regions.labels
                    or not set(replace) <= set(labels)
                ):
                    raise ValueError("Các lớp nhận diện không khớp")
        elif not detector.regions:
            raise ValueError("Cần cài mô hình vùng trước khi chấm")
        else:
            labels = detector.regions.labels
        counts = {label: [0, 0, 0] for label in labels}
        records = []
        seen = set()
        for i, row in enumerate(items):
            source = (ROOT / row["image"]).resolve()
            if (
                not source.is_relative_to(ROOT.resolve())
                or source in seen
                or (
                    candidate
                    and source.relative_to(ROOT.resolve()).parts[0]
                    in detector.used_sessions
                )
                or any(
                    is_holdout(p) for p in source.parents if p.parent == ROOT.resolve()
                )
            ):
                raise ValueError("Invalid, duplicate or reserved image")
            seen.add(source)
            if any(
                not (0 <= k < len(labels) and 0 <= x < r <= 320 and 0 <= y < b <= 180)
                for k, x, y, r, b in row["boxes"]
            ):
                raise ValueError("Invalid annotation")
            with Image.open(source) as img:
                rgb = img.convert("RGB")
            boxes = detector.detect(np.asarray(rgb))
            if baseline:
                boxes = [b for b in boxes if b.label in replace] + [
                    b
                    for b in baseline.detect(np.asarray(rgb))
                    if b.label not in replace
                ]
            objects = [b for b in boxes if b.label in labels]
            rects = rectangles(objects, (320, 180))
            results = {}
            for k, name in enumerate(labels):
                positives = [b[1:] for b in row["boxes"] if b[0] == k]
                pred = [r for r, b in zip(rects, objects) if b.label == name]
                pairs = match(positives, pred)
                results[name] = {"pred": pred, "truth": positives, "pairs": pairs}
                counts[name] = [
                    a + b
                    for a, b in zip(
                        counts[name], (len(pairs), len(pred), len(positives))
                    )
                ]
            records.append({"image": row["image"], "results": results})
            layer = draw(
                Frame(0, "", "", "", tuple(objects), 0, 0, True), rgb.size, None
            )
            Image.composite(
                layer, rgb, layer.convert("L").point(lambda x: 255 if x else 0)
            ).save(output / f"{i:03}.png")
        summary = {key: metrics(*nums) for key, nums in counts.items()}
        summary["total"] = metrics(*(sum(c) for c in zip(*counts.values())))
        (output / "scores.json").write_text(
            json.dumps(
                {"summary": summary, "frames": records}, ensure_ascii=False, indent=2
            ),
            encoding="utf8",
        )
        return summary
    finally:
        detector.close()
        if baseline:
            baseline.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--replace", nargs="+", default=())
    args = parser.parse_args()
    print(
        evaluate(args.annotations, args.output, args.candidate, args.cuda, args.replace)
    )
