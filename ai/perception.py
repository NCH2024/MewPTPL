"""Offline stride-four detector. Scene/HUD supervision is optional and never inferred from key presses."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from ai.dataset import MEAN, STD, is_holdout
from ai.geometry import Letterbox
from config.settings import ROOT

SIZE = (512, 288)
GRID = (128, 72)
SCENES = ("Cảnh chơi", "Bản đồ M", "Menu", "Hội thoại", "Chuyển cảnh")
HUD = ("Rìu", "Tưới", "Cần câu", "Vợt", "Tay không", "Nhặt")


def targets(boxes, count):
    """Normalized xyxy to per-class centers, log sizes and fractional offsets."""
    w, h = GRID
    heat = np.zeros((count, h, w), np.float32)
    reg = np.zeros((count, 4, h, w), np.float32)
    for k, l, t, r, b in boxes:
        if not (0 <= k < count and 0 <= l < r <= 1 and 0 <= t < b <= 1):
            raise ValueError("Invalid center target")
        x, y = (l + r) * w / 2, (t + b) * h / 2
        u, v = (r - l) * w, (b - t) * h
        i, j = int(x), int(y)
        sigma = np.clip(min(u, v) / 6, 1, 4)
        n = int(np.ceil(3 * sigma))
        y0, y1 = max(0, j - n), min(h, j + n + 1)
        x0, x1 = max(0, i - n), min(w, i + n + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        bump = np.exp(-((yy - j) ** 2 + (xx - i) ** 2) / (2 * sigma**2))
        patch = heat[k, y0:y1, x0:x1]
        np.maximum(patch, bump, out=patch)
        reg[k, :, j, i] = (np.log(u), np.log(v), x - i, y - j)
    return heat, reg


class Samples(Dataset):
    def __init__(self, path):
        src = json.loads(path.read_text(encoding="utf8"))
        self.labels = src["labels"]
        if not self.labels or len(set(self.labels)) != len(self.labels):
            raise ValueError("Invalid labels")
        self.items = []
        seen = set()
        for r in src["items"]:
            p = (ROOT / r["image"]).resolve()
            if p.parent.parent != ROOT.resolve() or is_holdout(p.parent):
                raise ValueError("Invalid or reserved session")
            if not p.is_file():
                raise FileNotFoundError(p)
            if p in seen or not ("boxes" in r or "scene" in r or r.get("hud")):
                raise ValueError("Ảnh trùng hoặc thiếu nhãn")
            seen.add(p)
            if "scene" in r and r["scene"] not in SCENES:
                raise ValueError("Nhãn cảnh không hợp lệ")
            if any(
                k not in HUD or v not in (0, 1) for k, v in r.get("hud", {}).items()
            ):
                raise ValueError("Nhãn HUD không hợp lệ")
            for k, x, y, u, v in r.get("boxes", []):
                if not (
                    0 <= k < len(self.labels)
                    and 0 <= x < u <= 320
                    and 0 <= y < v <= 180
                ):
                    raise ValueError("Invalid annotation")
            self.items.append((p, r))
        if not self.items:
            raise ValueError("Empty dataset")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, r = self.items[i]
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"))
        layout = Letterbox.fit(rgb.shape, SIZE)
        image = layout.apply(rgb)
        # HUD and scene labels require the original screen layout.
        augment = "hud" not in r and "scene" not in r
        flip = augment and np.random.random() < 0.5
        z = np.random.uniform(0.77, 1.20) if augment else 1
        dx, dy = (1 - z) / 2 + (
            np.random.uniform(-0.06, 0.06, 2) if augment else np.zeros(2)
        )
        if augment:
            image = cv.warpAffine(
                image,
                np.float32([[z, 0, dx * SIZE[0]], [0, z, dy * SIZE[1]]]),
                SIZE,
                borderValue=(114, 114, 114),
            )
            if flip:
                image = image[:, ::-1]
        boxes = []
        for k, x, y, u, v in r.get("boxes", []):
            l, t, a, b = layout.project((x / 320, y / 180, u / 320, v / 180))
            l, a = max(0, l * z + dx), min(1, a * z + dx)
            t, b = max(0, t * z + dy), min(1, b * z + dy)
            if a - l < 0.012 or b - t < 0.02:
                continue
            if flip:
                l, a = 1 - a, 1 - l
            boxes.append((k, l, t, a, b))
        heat, reg = targets(boxes, len(self.labels))
        pixels = image.astype(np.float32) / 255
        if augment:
            pixels = np.clip(
                pixels * np.float32(np.random.uniform(0.77, 1.2, (1, 1, 3))), 0, 1
            )
        x = ((pixels - MEAN) / STD).transpose(2, 0, 1)
        scene = SCENES.index(r["scene"]) if "scene" in r else -1
        hud = np.array([r.get("hud", {}).get(label, -1) for label in HUD], np.float32)
        return x, heat, reg, "boxes" in r, scene, hud


class Perception(nn.Module):
    def __init__(self, count, pretrained=True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.body = mobilenet_v3_small(weights=weights).features[:9]
        self.body[:4].requires_grad_(False)
        self.neck = nn.Sequential(
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
        )
        self.peak = nn.Conv2d(48, count, 1)
        nn.init.constant_(self.peak.bias, -3)
        self.reg = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 4 * count, 1)
        )
        self.spatial = nn.Sequential(
            nn.AvgPool2d((6, 10), (6, 10)),
            nn.Flatten(),
            nn.Linear(48 * 9, 256),
            nn.LayerNorm(256),
        )
        self.scene = nn.Linear(256, len(SCENES))
        self.context = nn.Linear(256, 48)
        self.hud = nn.Linear(256, len(HUD))

    def forward(self, x):
        layers = []
        for i, block in enumerate(self.body):
            x = block(x)
            if i in (1, 3, 5, 8):
                layers.append(
                    F.interpolate(x, (72, 128), mode="bilinear", align_corners=False)
                )
        f = self.neck(torch.cat(layers, 1))
        vector = self.spatial(x)
        f = f + self.context(vector)[:, :, None, None]
        return self.peak(f), self.reg(f), self.scene(vector), self.hud(vector), vector


def loss(outputs, batch):
    logits, reg, scene, hud, _ = outputs
    _, heat, boxes, known, cls, tools = batch
    pos = heat.eq(1)
    denom = pos.sum().clamp_min(1)
    p = logits.float().sigmoid().clamp(1e-5, 1 - 1e-5)
    focal = torch.where(
        pos, -((1 - p) ** 2) * p.log(), -p.square() * (1 - heat) ** 4 * torch.log1p(-p)
    )
    detection = (focal * known[:, None, None, None]).sum() / denom
    delta = F.smooth_l1_loss(reg.float().reshape_as(boxes), boxes, reduction="none")
    detection = detection + (delta * pos.unsqueeze(2)).sum() / denom
    scene_loss = F.cross_entropy(
        scene.float(), cls, ignore_index=-1, reduction="sum"
    ) / (cls >= 0).sum().clamp_min(1)
    bce = F.binary_cross_entropy_with_logits(
        hud.float(), tools.clamp_min(0), reduction="none"
    )
    return (
        detection
        + scene_loss
        + (bce * (tools >= 0)).sum() / (tools >= 0).sum().clamp_min(1)
    )


def train(annotations, out, epochs=28, batch_size=8):
    import onnx

    from ai.inference import session

    if epochs < 1 or batch_size < 1:
        raise ValueError("Số epoch và kích thước lô phải dương")
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)
    cv.setNumThreads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Samples(annotations)
    out.mkdir(exist_ok=False, parents=True)
    net = Perception(len(data.labels)).to(device)
    loader = DataLoader(
        data, batch_size=batch_size, shuffle=True, pin_memory=device.type == "cuda"
    )
    opt = torch.optim.AdamW(
        [
            {"params": net.body.parameters(), "lr": 0.0002},
            {
                "params": [
                    p
                    for name, p in net.named_parameters()
                    if not name.startswith("body.")
                ],
                "lr": 0.003,
            },
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    print(device, len(data), flush=True)
    for epoch in range(epochs):
        net.train()
        net.body.eval()
        total = 0.0
        for batch in loader:
            batch = [t.to(device, non_blocking=True) for t in batch]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                value = loss(net(batch[0]), batch)
            if not torch.isfinite(value):
                raise ValueError("Loss không hữu hạn")
            scaler.scale(value).backward()
            scaler.step(opt)
            scaler.update()
            total += value.item() * len(batch[0])
        sched.step()
        print(epoch + 1, round(total / len(data), 5), flush=True)
    if device.type == "cuda":
        print("peak allocated MiB", torch.cuda.max_memory_allocated() / 2**20)
    net = net.eval().cpu()
    torch.save(net.state_dict(), out / "perception.pt")
    sample = batch[0][:1].cpu()
    path = out / "perception.onnx"
    names = ["centers", "boxes", "scene", "hud", "features"]
    torch.onnx.export(
        net,
        sample,
        str(path),
        input_names=["frames"],
        output_names=names,
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(path))
    with torch.no_grad():
        for actual, expected in zip(
            session(path).run(None, {"frames": sample.numpy()}), net(sample)
        ):
            np.testing.assert_allclose(
                actual, expected.numpy(), rtol=0.001, atol=0.0002
            )
    info = {
        "labels": data.labels,
        "size": SIZE,
        "pilot": True,
        "preprocess": "letterbox",
        "training_sessions": sorted({p.parent.name for p, _ in data.items}),
        "scenes": sorted({r["scene"] for _, r in data.items if "scene" in r}),
        "hud": sorted({name for _, r in data.items for name in r.get("hud", {})}),
    }
    (out / "perception.json").write_text(
        json.dumps(info, ensure_ascii=False), encoding="utf8"
    )
    print("Verified ONNX", path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("annotations", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--epochs", type=int, default=28)
    cli.add_argument("--batch-size", type=int, default=8)
    args = cli.parse_args()
    train(args.annotations, args.out, args.epochs, args.batch_size)
