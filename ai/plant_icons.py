"""Train and check a closed-set classifier for isolated RGBA icons, offline only."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def feature(image):
    im = image.convert("RGBA")
    alpha = im.getchannel("A")
    box = alpha.point(lambda p: 255 if p > 48 else 0).getbbox()
    if not box or alpha.getextrema()[0] == 255:
        raise ValueError("Cần biểu tượng nền trong suốt")
    cropped = im.crop(box)
    # Resize while preserving aspect ratio.
    scale = 30 / max(cropped.size)
    w, h = (max(1, round(v * scale)) for v in cropped.size)
    canvas = Image.new("RGBA", (32, 32))
    if max(cropped.size) > 30:
        cropped.thumbnail((30, 30), Image.Resampling.LANCZOS)
        w, h = cropped.size
    canvas.paste(
        cropped.resize((w, h), Image.Resampling.LANCZOS), ((32 - w) // 2, (32 - h) // 2)
    )
    a = np.asarray(canvas, dtype=np.float32) / 255
    a[:, :, :3] *= a[:, :, 3:]
    x = a.ravel()
    return x / np.linalg.norm(x)


def fit(images):
    """Multiclass ridge regression in the dual space with a linear kernel."""
    samples = []
    for image in images:
        for side in (None, 24, 40):
            samples.append(
                feature(
                    image
                    if side is None
                    else image.resize((side, side), Image.Resampling.LANCZOS)
                )
            )
    x = np.stack(samples)
    y = np.eye(len(images), dtype=np.float32).repeat(3, axis=0)
    gram = x @ x.T
    gram.flat[:: len(gram) + 1] += 0.05
    return x.T @ np.linalg.solve(gram, y)


def ranking(image, weights):
    scores = feature(image) @ weights
    return np.argsort(-scores)[:3].tolist()


def load(path):
    with Image.open(path) as im:
        return im.convert("RGBA")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(folder):
    rows = json.loads((folder / "sources.json").read_text(encoding="utf8"))
    ids = [r["id"] for r in rows]
    if (
        not ids
        or not all(k.isascii() and k.isdigit() for k in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Invalid plant IDs")
    paths = [folder / "icons" / f"{k}.webp" for k in ids]
    hashes = [digest(p) for p in paths]
    if len(set(hashes)) != len(ids):
        raise ValueError("One file assigned to multiple classes")
    weights = fit([load(p) for p in paths])
    np.savez_compressed(folder / "icons.npz", ids=ids, weights=weights)
    counts = Counter()
    for i, row in enumerate(rows):
        row["sha256"] = hashes[i]
        if not row.get("crosscheck"):
            continue
        other = folder / "compare" / f"{ids[i]}.webp"
        row["comparison_sha256"] = digest(other)
        if row["comparison_sha256"] in hashes:
            raise ValueError("Byte-identical evaluation input")
        image = load(other)
        for side in [None, 16]:
            test = (
                image
                if side is None
                else image.resize((side, side), Image.Resampling.LANCZOS)
            )
            result = ranking(test, weights)
            tag = "native" if side is None else "small"
            row[tag] = [ids[j] for j in result]
            counts[row["kind"], tag, "tested"] += 1
            counts[row["kind"], tag, "correct"] += int(result[0] == i)
    (folder / "dictionary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--predict", type=Path)
    args = parser.parse_args()
    if args.predict:
        with np.load(args.folder / "icons.npz", allow_pickle=False) as net:
            print(net["ids"][ranking(load(args.predict), net["weights"])].tolist())
    else:
        print(train(args.folder))
