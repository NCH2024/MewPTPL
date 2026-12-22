import csv
import json
import time

import numpy as np
import pytest
import torch

from ai.context import STEPS, WIDTH, Observer, context
from ai.dataset import KEYS, N, is_holdout
from ai.geometry import Letterbox
from ai.perception import Perception, Samples, loss, targets
from ai.temporal import Windows, event_score, fit, softened
from overlay.centers import decode
from overlay.detection import Box
from overlay.tracking import Tracker
from recorder.data import DataRecorder
from tests.test_phase1 import Desktop


def test_multitask_mask():
    torch.set_num_threads(2)
    model = Perception(2, pretrained=False)
    inputs = torch.zeros(1, 3, 288, 512)
    outputs = model(inputs)
    assert outputs[0].shape == (1, 2, 72, 128) and outputs[-1].shape == (1, 256)
    heat, reg = targets([(0, 0.1, 0.2, 0.15, 0.25)], 2)
    batch = (
        inputs,
        torch.from_numpy(heat[None]),
        torch.from_numpy(reg[None]),
        torch.tensor([True]),
        torch.tensor([-1]),
        torch.full((1, 6), -1.0),
    )
    value = loss(outputs, batch)
    assert torch.isfinite(value)
    value.backward()
    assert not model.hud.weight.grad.any() and not model.scene.weight.grad.any()
    assert model.context.weight.grad.any()


def test_reject_used_or_locked_folders(tmp_path, monkeypatch):
    from ai.temporal import train

    monkeypatch.setattr("ai.temporal.ROOT", tmp_path)
    meta = {"training_sessions": ["old"]}
    (tmp_path / "perception.json").write_text(json.dumps(meta))
    (tmp_path / "holdout").mkdir()
    (tmp_path / "holdout/locked.txt").touch()
    with pytest.raises(ValueError, match="tách phiên"):
        train(tmp_path, [tmp_path / "train"], [tmp_path / "old"], tmp_path / "out")
    with pytest.raises(ValueError, match="khóa"):
        train(tmp_path, [tmp_path / "locked"], [tmp_path / "val"], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_centers_split_and_class_nms():
    boxes = [
        (0, 0.2, 0.1, 0.25, 0.3),
        (0, 0.26, 0.1, 0.31, 0.3),
        (1, 0.2, 0.1, 0.25, 0.3),
        (1, 0.7, 0.1, 0.75, 0.3),
    ]
    h, r = targets(boxes, 2)
    logits = np.where(h == 1, 5, -10).astype(np.float32)
    names = ["Thân cây", "Nhân vật"]
    layout = Letterbox.fit((540, 960), (512, 288))
    decoded = decode(names, logits, r.reshape(8, 72, 128), layout)
    assert len(decoded) == 4
    for k, l, t, u, v in boxes:
        assert any(
            b.label == names[k] and np.allclose(b.bounds, [l, t, u, v]) for b in decoded
        )
    logits[1, :, 80:] = np.minimum(logits[1, :, 80:], 1)
    assert len(decode(names, logits, r.reshape(8, 72, 128), layout)) == 3
    h, r = targets([(0, 0.1, 0.2, 0.5, 0.6), (0, 0.14, 0.2, 0.54, 0.6)], 1)
    assert len(decode(names[:1], np.where(h == 1, 5.0, -10.0), r[0], layout)) == 1
    with pytest.raises(ValueError):
        decode(names, h, r, layout)


@pytest.mark.parametrize("purpose", ["trees", "flowers", "holdout", "detail"])
def test_new_sessions(purpose, tmp_path, monkeypatch):
    r = DataRecorder(Desktop(), tmp_path)
    r.configure((1, 2), 10, purpose)
    r.command("toggle")
    try:
        deadline = time.monotonic() + 3
        while r.count < 1 and time.monotonic() < deadline and not r.error:
            time.sleep(0.02)
        assert not r.configure(None, 8)
    finally:
        r.command("stop")
        r.worker.join(3)
    assert not r.error
    (log,) = tmp_path.glob("*/actions.jsonl")
    assert is_holdout(log.parent) == (purpose == "holdout")
    assert (
        json.loads((log.parent / "session.json").read_text(encoding="utf8"))["purpose"]
        == purpose
    )
    first = json.loads(log.read_text().splitlines()[0])
    if purpose == "detail":
        assert (log.parent / first["detail"]).exists()
    else:
        with (tmp_path / "NHAT_KY_PHIEN.csv").open(encoding="utf8", newline="") as file:
            (record,) = list(csv.DictReader(file))
        assert (
            record["Tên thư mục phiên"] == log.parent.name
            and not record["Kết quả thực tế"]
        )
    if purpose == "holdout":
        monkeypatch.setattr("ai.perception.ROOT", tmp_path)
        p = tmp_path / "annotations.json"
        p.write_text(
            json.dumps(
                {
                    "labels": ["a"],
                    "items": [{"image": log.parent.name + "/" + first["image"]}],
                }
            )
        )
        with pytest.raises(ValueError, match="reserved"):
            Samples(p)


def test_context_nearest_and_hud():
    state = Tracker().update(
        [
            Box("Nhân vật", (0.3, 0.3, 0.5, 0.5), 1),
            Box("Thân cây", (0.8, 0.8, 1, 1), 0.9),
            Box("Luống hoa", (0.5, 0.5, 0.6, 0.7), 0.9),
            Box("HUD Rìu", (0, 0, 0.1, 0.1), 0.8),
            Box("HUD Nhặt", (0, 0, 0.1, 0.1), 0.92),
        ]
    )
    v = context(state)
    assert v[:6] == pytest.approx([1, 0.15, 0.20, 0.10, 0.20, 1])
    assert v[-1] == pytest.approx(0.92)


def test_camera_cuts_and_cache(monkeypatch):
    from unittest.mock import Mock

    net = Mock()
    net.observe.return_value = ((), np.ones(256, dtype=np.float32))
    monkeypatch.setattr("ai.context.CenterDetector", lambda *a: net)
    monkeypatch.setattr(
        "ai.context.Detector", lambda **kw: Mock(detect=lambda frame: ())
    )
    obs = Observer(None)
    rgb = np.random.default_rng(4).integers(0, 255, (180, 320, 3), dtype=np.uint8)
    for i in range(STEPS):
        obs.observe(rgb, i * 100)
    assert net.observe.call_count == STEPS
    assert obs.window().shape == (1, STEPS, WIDTH)
    assert not obs.window()[0, :, 256:512].any()
    obs.observe(rgb, 5000)
    assert obs.window() is None and len(obs.frames) == 1
    obs.observe(np.zeros_like(rgb), 5100)
    assert not obs.frames


def test_onset():
    x = np.array([0, 1, 0, 0, 1], np.float32)
    assert softened(x) == pytest.approx([0.60653, 1, 0.60653, 0.60653, 1], abs=1e-5)
    assert event_score(x, [1, 1, 0, 1, 0]) == (2, 3, 2)
    assert event_score(x, [1, 1, 0, 1, 0], 0) == (1, 3, 2)


def test_offline_gru_export(tmp_path):
    torch.set_num_threads(2)
    features = np.zeros((22, WIDTH), np.float32)
    actions = np.zeros((22, N + 2), np.float32)
    features[:, 0] = np.arange(22)
    actions[STEPS, len(KEYS) + KEYS.index("f")] = 1
    actions[STEPS, -2] = 0.2
    data = Windows([(features, actions), (features.copy(), actions.copy())])
    assert len(data) == 12 and data[0][0][-1, 0] == STEPS - 1
    assert data[6][0][0, 0] == 0
    result = fit(data, data, tmp_path, 1, "cpu")
    assert result["turn_frames"] == 2 and result["frames"] == 12
    assert (tmp_path / "policy_gru.onnx").stat().st_size < 300 * 1024
