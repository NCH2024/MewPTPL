"""Run training in a spawned process. Only publish fully verified models."""

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from ai.dataset import COLUMNS, LENGTH, MEAN, SCALE, SIZE, STD, N, split
from ai.inference import session
from config.preferences import EXTERNAL, MODELS


def train(
    folders,
    kind="mobile",
    epochs=5,
    output=MODELS,
    icons=None,
    finetune=False,
    progress=print,
    cancel=None,
):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    from ai.model import Policy

    def check():
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Đã hủy huấn luyện")

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(42)
    progress("Kiểm tra dữ liệu…")
    trainset, valset = split(folders)
    check()
    counts = np.sum([w[-1].action[:N] for w in trainset.windows], axis=0)
    if counts.sum() == 0:
        raise ValueError("Chưa có thao tác trong tập train. Hãy ghi thêm bằng F9.")
    weight = np.clip((len(trainset) - counts) / np.maximum(counts, 1), 1, 10)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    progress(f"Nạp {kind} · {device} · {len(trainset)} train / {len(valset)} val")
    net = Policy(kind).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    binary = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    camera = nn.SmoothL1Loss(beta=0.1)
    output.mkdir(parents=True, exist_ok=True)
    dest = output / (datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:6])
    with tempfile.TemporaryDirectory(dir=output) as work:
        folder = Path(work) / "export"
        folder.mkdir()
        best = float("inf")
        metrics = []
        for epoch in range(epochs):
            check()
            if kind == "mobile" and finetune and epoch == max(1, epochs // 2):
                net.encoder[0][-1].requires_grad_(True)
                opt.param_groups[0]["lr"] = 1e-4
            stats = {}
            for training, data in [(True, trainset), (False, valset)]:
                net.train(training)
                if kind == "mobile":
                    net.encoder.eval()  # keep ImageNet BatchNorm statistics
                total = tp = fp = fn = mae = 0
                loader = DataLoader(data, batch_size=4, shuffle=training)
                with torch.set_grad_enabled(training):
                    for i, (frames, history, labels) in enumerate(loader):
                        check()
                        x, h, y = (
                            frames.to(device),
                            history.to(device),
                            labels.to(device),
                        )
                        with torch.amp.autocast(
                            "cuda", enabled=training and device.type == "cuda"
                        ):
                            logits, motion = net(x, h)
                            loss = binary(logits, y[:, :N]) + camera(motion, y[:, N:])
                        if not torch.isfinite(loss):
                            raise ValueError("Loss không hữu hạn")
                        if training:
                            opt.zero_grad()
                            scaler.scale(loss).backward()
                            scaler.step(opt)
                            scaler.update()
                            if i % 20 == 0:
                                progress(
                                    f"Epoch {epoch + 1}/{epochs} · {i + 1}/{len(loader)}"
                                )
                        else:
                            pred = logits.sigmoid() >= 0.65
                            truth = y[:, :N].bool()
                            tp += (pred & truth).sum().item()
                            fp += (pred & ~truth).sum().item()
                            fn += (~pred & truth).sum().item()
                            mae += (motion - y[:, N:]).abs().sum().item()
                        total += loss.item() * len(x)
                stats["train" if training else "val"] = total / len(data)
            stats.update(
                f1=2 * tp / max(1, 2 * tp + fp + fn),
                mae=mae * SCALE / (2 * len(valset)),
            )
            metrics.append(stats)
            progress(
                f"Epoch {epoch + 1}/{epochs} · loss {stats['train']:.3f} · val {stats['val']:.3f} · F1 {stats['f1']:.2f} · camera {stats['mae']:.1f}px"
            )
            if stats["val"] < best:
                best = stats["val"]
                torch.save(net.state_dict(), folder / "best.pt")

        def export(model, args, inputs, outputs, name):
            import onnx

            check()
            model.cpu().eval()
            path = folder / name
            with torch.no_grad():
                expected = model(*args)
                torch.onnx.export(
                    model,
                    args,
                    str(path),
                    input_names=inputs,
                    output_names=outputs,
                    opset_version=17,
                    dynamo=False,
                )
            onnx.checker.check_model(str(path))
            result = session(path).run(
                None, {k: v.numpy() for k, v in zip(inputs, args)}
            )
            expected = expected if isinstance(expected, tuple) else (expected,)
            for ref, out in zip(expected, result, strict=True):
                np.testing.assert_allclose(out, ref.numpy(), atol=1e-4, rtol=1e-3)

        check()
        progress("Đối chiếu PyTorch và ONNX…")
        net.cpu().load_state_dict(
            torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        )
        export(
            net,
            (frames[:1], history[:1]),
            ["frames", "history"],
            ["buttons", "camera"],
            "model.onnx",
        )
        classes = []
        if icons:
            from ai.icon_classifier import train_icons

            progress("Huấn luyện biểu tượng…")
            classes = train_icons(icons, kind, epochs, check, export)
        fps = int(np.median([w[-1].fps for w in trainset.windows]))
        meta = {
            "version": 1,
            "pilot": True,
            "kind": kind,
            "columns": COLUMNS,
            "length": LENGTH,
            "fps": fps,
            "size": SIZE,
            "scale": SCALE,
            "mean": MEAN.tolist(),
            "std": STD.tolist(),
            "enabled": (counts > 0).tolist(),
            "mouse_axes": np.any(
                [w[-1].action[N:] != 0 for w in trainset.windows], axis=0
            ).tolist(),
            "metrics": metrics,
            "icons": classes,
        }
        (folder / "metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf8"
        )
        check()
        folder.rename(dest)
    return dest


def worker(folders, kind, epochs, icons, finetune, messages, cancel, output=MODELS):
    try:
        result = train(
            folders,
            kind,
            epochs,
            output=output,
            icons=EXTERNAL if icons else None,
            finetune=finetune,
            progress=messages.put,
            cancel=cancel,
        )
        messages.put(f"Đã lưu {result.name}")
    except ImportError as exc:
        messages.put(f"Cài requirements-train.txt · {exc}")
    except Exception as exc:  # noqa: BLE001 - report worker errors to the UI
        messages.put(f"Huấn luyện dừng · {exc}")
