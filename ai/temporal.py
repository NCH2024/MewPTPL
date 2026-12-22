"""Offline 10 FPS pilot. No keyboard, mouse or controller access."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ai.context import STEPS, WIDTH, Observer
from ai.dataset import KEYS, SCALE, has_labels, is_holdout, read_session
from ai.evaluate_regions import metrics
from ai.inference import session
from config.settings import ROOT

K = len(KEYS)


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce = nn.Sequential(nn.Linear(512, 48), nn.LayerNorm(48), nn.SiLU())
        self.gru = nn.GRU(48 + WIDTH - 512, 64, batch_first=True)
        self.hold = nn.Linear(64, K)
        self.onset = nn.Linear(64, K)
        self.direction = nn.Linear(64, 6)
        self.size = nn.Linear(64, 2)

    def forward(self, x):
        visual = self.reduce(x[:, :, :512])
        y, _ = self.gru(torch.cat((visual, x[:, :, 512:]), dim=-1))
        h = y[:, -1]
        return (
            self.hold(h),
            self.onset(h),
            self.direction(h).reshape(-1, 2, 3),
            self.size(h).sigmoid(),
        )


def softened(taps):
    target = taps.copy()
    weight = np.exp(-0.5)
    target[1:] = np.maximum(target[1:], weight * taps[:-1])
    target[:-1] = np.maximum(target[:-1], weight * taps[1:])
    return target


def event_score(truth, pred, tolerance=1):
    # Both arrays cover one uninterrupted segment. Match in chronological order.
    events = np.flatnonzero(truth)
    guesses = np.flatnonzero(pred)
    i = hits = 0
    for guess in guesses:
        while i < len(events) and events[i] < guess - tolerance:
            i += 1
        if i < len(events) and events[i] <= guess + tolerance:
            hits += 1
            i += 1
    return hits, len(guesses), len(events)


class Windows(Dataset):
    def __init__(self, segments):
        self.segments = []
        self.indices = []
        self.ends = [0]
        for features, actions in segments:
            if len(features) != len(actions):
                raise ValueError("Lệch nhãn")
            if len(features) <= STEPS:
                continue
            n = len(self.segments)
            self.segments.append((features, actions, softened(actions[:, K : 2 * K])))
            self.indices.extend((n, t) for t in range(STEPS, len(features)))
            self.ends.append(len(self.indices))
        if not self.indices:
            raise ValueError("Thiếu chuỗi hợp lệ 10 FPS")
        self.labels = np.stack([self.segments[n][1][t] for n, t in self.indices])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        n, t = self.indices[i]
        x, y, soft = self.segments[n]
        return x[t - STEPS : t], y[t], soft[t]

    def loader(self):
        y = self.labels
        turns = (np.abs(y[:, -2:]) * SCALE >= 3).any(1) | y[:, 1:4].any(1)
        weights = 1 + 2 * turns + 3 * y[:, K : 2 * K].any(1)
        return DataLoader(
            self, batch_size=32, sampler=WeightedRandomSampler(weights, len(self))
        )


def segments(observer, folders):
    for folder in folders:
        rows = read_session(folder)
        observer.reset()
        x, y = [], []
        prev = None
        for r in rows:
            if r.fps != 10:
                raise ValueError("Chỉ nhận phiên 10 FPS")
            if r.map_open or (prev is not None and r.time - prev > 200):
                observer.reset()
                yield np.asarray(x), np.asarray(y)
                x, y = [], []
            prev = r.time
            if r.map_open:
                continue
            with Image.open(r.image) as im:
                v = observer.observe(np.asarray(im.convert("RGB")), r.time)
            if v is None:
                yield np.asarray(x), np.asarray(y)
                x, y = [], []
                continue
            x.append(v)
            y.append(r.action)
        yield np.asarray(x), np.asarray(y)


def objective(outputs, y, soft, pos_weight):
    hold, onset, direction, size = outputs
    hold_loss = F.binary_cross_entropy_with_logits(
        hold, y[:, :K], pos_weight=pos_weight
    )
    p = onset.sigmoid()
    focal = -(
        0.75 * soft * (1 - p).square() * F.logsigmoid(onset)
        + 0.25 * (1 - soft) * p.square() * F.logsigmoid(-onset)
    )
    mouse = y[:, -2:]
    turn = torch.where(mouse.abs() * SCALE >= 3, mouse.sign(), 0).long() + 1
    camera = F.cross_entropy(
        direction.flatten(0, 1), turn.flatten()
    ) + F.smooth_l1_loss(size, mouse.abs(), beta=0.1)
    return hold_loss + focal.sum(1).mean() + camera


def score(outputs, data):
    hold, onset, direction, size = outputs
    y = data.labels
    pred = np.concatenate((hold, onset), axis=1) >= 0

    def buttons(n):
        return metrics(
            int((pred[:, :n] * y[:, :n]).sum()),
            int(pred[:, :n].sum()),
            int(y[:, :n].sum()),
        )

    result = {"frames": len(data), "hold": buttons(K), "combined": buttons(2 * K)}
    for key in ("f", "mouse_left", "tab"):
        k = K + KEYS.index(key)
        for tol in (0, 1):
            pairs = [
                event_score(y[a:b, k], pred[a:b, k], tol)
                for a, b in zip(data.ends, data.ends[1:])
            ]
            result[f"{key}_tol{tol}"] = metrics(*(sum(s) for s in zip(*pairs)))
    rotating = np.abs(y[:, -2]) * SCALE >= 3
    sign = direction[:, 0].argmax(1) - 1
    result["turn_frames"] = int(rotating.sum())
    result["turn_accuracy"] = (
        float((sign[rotating] == np.sign(y[rotating, -2])).mean())
        if rotating.any()
        else None
    )
    result["camera_mae_px"] = float(np.abs(sign * size[:, 0] - y[:, -2]).mean() * SCALE)
    return result


def fit(train, val, out, epochs, device):
    import onnx

    torch.manual_seed(42)
    net = Temporal().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    count = train.labels[:, :K].sum(0)
    weight = torch.tensor(
        np.clip((len(train) - count) / np.maximum(count, 1), 1, 10), device=device
    )
    loader = train.loader()
    for _ in range(epochs):
        net.train()
        for x, y, soft in loader:
            opt.zero_grad(set_to_none=True)
            value = objective(net(x.to(device)), y.to(device), soft.to(device), weight)
            if not torch.isfinite(value):
                raise ValueError("Loss không hữu hạn")
            value.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    net.cpu().eval()
    sample = torch.from_numpy(val[0][0][None])
    path = out / "policy_gru.onnx"
    torch.onnx.export(
        net,
        sample,
        str(path),
        input_names=["context"],
        output_names=["hold", "onset", "direction", "magnitude"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(path))
    runtime = session(path)
    with torch.no_grad():
        for ref, got in zip(
            net(sample), runtime.run(None, {"context": sample.numpy()}), strict=True
        ):
            np.testing.assert_allclose(got, ref.numpy(), atol=0.0001, rtol=0.001)
    predictions = [runtime.run(None, {"context": x[None]}) for x, _, _ in val]
    return score([np.concatenate(v) for v in zip(*predictions)], val)


def train(candidate, training, validation, out, epochs=12, cuda=False):
    info = json.loads((candidate / "perception.json").read_text(encoding="utf8"))
    used = set(info["training_sessions"]) | set(info.get("calibration_sessions", []))
    folders = [p.resolve() for p in [*training, *validation]]
    if (
        not training
        or not validation
        or len(set(folders)) != len(folders)
        or any(p.resolve().name in used for p in validation)
    ):
        raise ValueError("Cần tách phiên xác thực khỏi phiên học và hiệu chỉnh")
    if any(
        p.parent != ROOT.resolve() or is_holdout(p) or not has_labels(p)
        for p in folders
    ):
        raise ValueError("Phiên bị khóa hoặc không có nhãn")
    if epochs < 1:
        raise ValueError("Số epoch không hợp lệ")
    torch.set_num_threads(3)
    observer = Observer(candidate, cuda)
    try:
        learning = Windows(segments(observer, training))
        val = Windows(segments(observer, validation))
    finally:
        observer.close()
    out.mkdir(parents=True, exist_ok=False)
    result = fit(learning, val, out, epochs, "cuda" if cuda else "cpu")
    report = {
        "pilot": True,
        "keys": KEYS,
        "frames": STEPS,
        "train": [p.name for p in training],
        "validation": [p.name for p in validation],
        "metrics": result,
    }
    (out / "pilot.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("candidate", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--training", type=Path, nargs="+", required=True)
    cli.add_argument("--validation", type=Path, nargs="+", required=True)
    cli.add_argument("--cuda", action="store_true")
    args = cli.parse_args()
    print(
        train(args.candidate, args.training, args.validation, args.out, cuda=args.cuda)
    )
