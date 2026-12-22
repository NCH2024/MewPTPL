"""Train a dense map of object classes from annotated gameplay frames.

Boxes in the local JSON are [class index, left, top, right, bottom] on a
320 x 180 reference. These are weak region labels, not pixel-perfect masks.
"""

import argparse
import json
import random
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from ai.dataset import MEAN, STD
from ai.geometry import Letterbox
from config.settings import ROOT

WIDTH, HEIGHT = 448, 256


class Regions(nn.Module):
    def __init__(self, classes):
        super().__init__()
        base = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).features
        self.body = base[:9].requires_grad_(False)
        self.head = nn.Sequential(
            nn.BatchNorm2d(16 + 24 + 40 + 48),
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Dropout2d(0.12),
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, classes, 1),
        )

    def encode(self, x):
        outputs = []
        for i, block in enumerate(self.body):
            x = block(x)
            if i in (1, 3, 5, 8):
                outputs.append(
                    F.interpolate(
                        x,
                        (HEIGHT // 8, WIDTH // 8),
                        mode="bilinear",
                        align_corners=False,
                    )
                )
        return torch.cat(outputs, 1)

    def forward(self, frames):
        return self.head(self.encode(frames)).sigmoid()


def aligned(image, boxes, count):
    layout = Letterbox.fit(image.shape, (WIDTH, HEIGHT))
    targets = []
    for k, x, y, u, v in boxes:
        if not (0 <= k < count and 0 <= x < u <= 320 and 0 <= y < v <= 180):
            raise ValueError("Invalid training box")
        l, t, r, b = layout.project((x / 320, y / 180, u / 320, v / 180))
        targets.append([k, l * 320, t * 180, r * 320, b * 180])
    return layout.apply(image), targets


def example(image, boxes, count, augment, partner=None):
    image, boxes = aligned(image, boxes, count)
    if augment and partner is not None:
        other_img, other_boxes = aligned(*partner, count)
        h1, w1 = image.shape[:2]
        hw, hh = w1 // 2, h1 // 2
        # Neutral ambient canvas avoids teaching unlabeled background objects as negatives.
        ambient = np.rint(image.mean(axis=(0, 1), keepdims=True)).astype(np.uint8)
        canvas = np.broadcast_to(ambient, image.shape).copy()
        y0 = (h1 - hh) // 2
        canvas[y0 : y0 + hh, :hw] = cv.resize(
            image, (hw, hh), interpolation=cv.INTER_AREA
        )
        canvas[y0 : y0 + hh, hw : 2 * hw] = cv.resize(
            other_img, (hw, hh), interpolation=cv.INTER_AREA
        )
        merged = [
            [k, x * 0.5, 45 + y * 0.5, u * 0.5, 45 + v * 0.5] for k, x, y, u, v in boxes
        ] + [
            [k, 160 + x * 0.5, 45 + y * 0.5, 160 + u * 0.5, 45 + v * 0.5]
            for k, x, y, u, v in other_boxes
        ]
        image, boxes = canvas, merged
    zoom = random.uniform(0.70, 1.25) if augment else 1.0
    zx = zy = zoom
    dx = random.uniform(-0.18, 0.18) if augment else 0.0
    dy = random.uniform(-0.10, 0.10) if augment else 0.0
    left, top = (1 - zx) / 2 + dx, (1 - zy) / 2 + dy
    h, w = image.shape[:2]
    mat = np.float32(
        [[WIDTH * zx / w, 0, left * WIDTH], [0, HEIGHT * zy / h, top * HEIGHT]]
    )
    img = (
        cv.warpAffine(image, mat, (WIDTH, HEIGHT), borderValue=(114, 114, 114))
        if augment
        else image
    )
    target = np.zeros((count, HEIGHT // 8, WIDTH // 8), np.float32)
    gw, gh = WIDTH // 8, HEIGHT // 8
    for k, x, y, u, v in boxes:
        if not (0 <= k < count and 0 <= x < u <= 320 and 0 <= y < v <= 180):
            raise ValueError("Invalid training box")
        fx, fu = ((np.array([x, u]) / 320) * zx + left) * gw
        fy, fv = ((np.array([y, v]) / 180) * zy + top) * gh
        if fu <= 0 or fv <= 0 or fx >= gw or fy >= gh:
            continue
        ix, iu = max(0, int(np.floor(fx))), min(gw, int(np.ceil(fu)))
        iy, iv = max(0, int(np.floor(fy))), min(gh, int(np.ceil(fv)))
        if ix < iu and iy < iv:
            target[k, iy:iv, ix:iu] = 1
    if augment and random.random() < 0.5:
        img = img[:, ::-1]
        target = target[:, :, ::-1].copy()
    rgb = img.astype(np.float32) / 255
    if augment:
        gain = np.random.uniform(0.8, 1.16, (1, 1, 3)).astype(np.float32)
        if random.random() < 0.35:
            gain *= np.float32([0.58, 0.68, 0.96])
        rgb = np.clip(
            rgb * gain * random.uniform(0.78, 1.16) + random.uniform(-0.035, 0.05), 0, 1
        )
    return ((rgb - MEAN) / STD).transpose(2, 0, 1), target


def load_labels(path):
    data = json.loads(path.read_text(encoding="utf8"))
    if not data["items"] or not data["labels"]:
        raise ValueError("Empty region dataset")
    items = []
    for sample in data["items"]:
        image = (ROOT / sample["image"]).resolve()
        if (
            not image.is_relative_to(ROOT.resolve())
            or len(image.relative_to(ROOT.resolve()).parts) != 2
            or (ROOT / "holdout" / (image.parent.name + ".txt")).exists()
        ):
            raise ValueError("Invalid or reserved session")
        with Image.open(image) as im:
            items.append((np.asarray(im.convert("RGB")), sample["boxes"]))
    return data["labels"], items


def train(annotations, out, epochs=16, copies=7):
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)
    cv.setNumThreads(1)
    labels, items = load_labels(annotations)
    out.mkdir(exist_ok=True, parents=True)
    net = Regions(len(labels)).eval().to(memory_format=torch.channels_last)
    encodings = []
    masks = []
    with torch.no_grad():
        for rep in range(copies):
            for i in range(0, len(items), 12):
                xs, ys = zip(
                    *(
                        example(
                            img,
                            b,
                            len(labels),
                            rep != 0,
                            random.choice(items)
                            if rep != 0 and random.random() < 0.24
                            else None,
                        )
                        for img, b in items[i : i + 12]
                    )
                )
                x = torch.from_numpy(np.stack(xs)).contiguous(
                    memory_format=torch.channels_last
                )
                encodings.append(net.encode(x).half())
                masks.append(torch.from_numpy(np.stack(ys)))
            print("Features", rep + 1, copies, flush=True)
    feats = torch.cat(encodings)
    targets = torch.cat(masks)
    del encodings, masks
    weights = (
        ((1 - targets.mean((0, 2, 3))) / targets.mean((0, 2, 3)).clamp(min=0.001))
        .sqrt()
        .clamp(2, 10)
    )
    print("Encoded", feats.shape, weights, flush=True)
    opt = torch.optim.AdamW(net.head.parameters(), lr=0.004, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=4e-4)
    best_loss = float("inf")
    best_head = None
    net.head.train()
    for epoch in range(epochs):
        loss_sum = 0.0
        for ids in torch.randperm(len(feats)).split(16):
            y = targets[ids]
            logits = net.head(
                feats[ids].float().contiguous(memory_format=torch.channels_last)
            )
            p = logits.sigmoid()
            loss = F.binary_cross_entropy_with_logits(
                logits, y, pos_weight=weights[:, None, None]
            )
            axes = (0, 2, 3)
            dice = (2 * (p * y).sum(axes) + 1) / (p.sum(axes) + y.sum(axes) + 1)
            loss = loss + 0.35 * (1 - dice.mean())
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(ids)
        sched.step()
        avg_loss = loss_sum / len(feats)
        print(epoch + 1, avg_loss, flush=True)
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_head = {
                k: v.detach().clone() for k, v in net.head.state_dict().items()
            }
        if epoch + 1 in (6, 10, epochs):
            torch.save(net.head.state_dict(), out / f"head-{epoch + 1}.pt")
    if best_head is not None:
        net.head.load_state_dict(best_head)
    export(net, labels, out, x[:1])


@torch.no_grad()
def export(net, labels, out, sample):
    import onnx

    from ai.inference import session

    net.eval()
    path = out / "objects.onnx"
    torch.onnx.export(
        net,
        sample,
        str(path),
        input_names=["frames"],
        output_names=["regions"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(path))
    pred = session(path).run(None, {"frames": sample.numpy()})[0]
    np.testing.assert_allclose(pred, net(sample).numpy(), atol=1e-4, rtol=1e-3)
    (out / "objects.json").write_text(
        json.dumps(
            {"labels": labels, "size": [WIDTH, HEIGHT], "preprocess": "letterbox"},
            ensure_ascii=False,
        ),
        encoding="utf8",
    )
    print("Verified ONNX", path, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("annotations", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    train(args.annotations, args.out)
