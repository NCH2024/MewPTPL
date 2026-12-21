import asyncio
import base64
import io
import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from ai.dataset import COLUMNS, N
from ai.inference import Action, Inference
from config.preferences import Preferences
from controller.runtime import Runtime
from overlay.detection import Box, decode_regions
from overlay.render import Frame, draw
from overlay.tracking import Tracker, box_color, classify_scene
from tests.test_ai import dataset
from tests.test_phase1 import Desktop
from tests.test_planet import screen
from ui.app import build


def textured_frame(seed=7):
    rng = np.random.default_rng(seed)
    return rng.integers(35, 220, (180, 320, 3), dtype=np.uint8)


def test_tracker_assigns_ids_and_resets_on_scene_cut():
    tracker = Tracker(max_missed=2, max_gap=0.45)
    rgb = textured_frame(1)
    b1 = (
        Box("Nhân vật", (0.44, 0.36, 0.56, 0.82), 0.99),
        Box("Thân cây", (0.20, 0.30, 0.32, 0.78), 0.95),
        Box("Luống hoa", (0.60, 0.40, 0.85, 0.80), 0.93),
        Box("HUD Rìu", (0.88, 0.72, 0.97, 0.92), 0.91),
    )
    snap1 = tracker.update(b1, rgb, 1.0)
    assert snap1.scene == "Cảnh chơi"
    assert snap1.tool == "Rìu"
    assert snap1.target == "Thân cây #02"
    tags1 = {t.label: t.tag for t in snap1.tracks if not t.label.startswith("HUD ")}
    assert tags1["Nhân vật"] == "Nhân vật #01"
    assert tags1["Thân cây"] == "Thân cây #02"

    # Slight motion preserves track IDs
    b2 = (
        Box("Nhân vật", (0.45, 0.36, 0.57, 0.82), 0.99),
        Box("Thân cây", (0.21, 0.31, 0.33, 0.79), 0.96),
        Box("HUD Rìu", (0.88, 0.72, 0.97, 0.92), 0.91),
    )
    snap2 = tracker.update(b2, rgb, 1.1)
    tags2 = {t.label: t.tag for t in snap2.tracks if not t.label.startswith("HUD ")}
    assert tags2["Nhân vật"] == "Nhân vật #01"
    assert tags2["Thân cây"] == "Thân cây #02"

    # Ambiguous equidistant targets are reported conservatively
    ambiguous = (
        Box("Nhân vật", (0.45, 0.40, 0.55, 0.80), 0.99),
        Box("Thân cây", (0.25, 0.40, 0.35, 0.80), 0.95),
        Box("Thân cây", (0.65, 0.40, 0.75, 0.80), 0.94),
        Box("HUD Rìu", (0.88, 0.72, 0.97, 0.92), 0.91),
    )
    snap_amb = tracker.update(ambiguous, rgb, 1.2)
    assert "Nhiều thân cây gần nhau" in snap_amb.target

    # Scene cut (M map or dark loading screen) resets active tracking IDs
    assert classify_scene(screen()) == "Bản đồ M"
    assert classify_scene(np.zeros((180, 320, 3), np.uint8)) == "Chuyển cảnh"
    cut = tracker.update(b2, screen(), 1.3)
    assert cut.scene == "Bản đồ M" and not [
        t for t in cut.tracks if not t.label.startswith("HUD ")
    ]
    resumed = tracker.update(b2, rgb, 1.4)
    assert any(t.tag == "Nhân vật #01" for t in resumed.tracks)


def test_multi_character_decoding_preserves_single_player_precision():
    maps = np.zeros((2, 32, 56), np.float32)
    # Three comparable characters on stage + one tiny noise speck
    maps[0, 10:21, 8:13] = 0.99
    maps[0, 10:21, 24:29] = 0.99
    maps[0, 11:21, 40:45] = 0.988
    maps[0, 16:20, 50:52] = 0.99
    boxes = decode_regions(["Nhân vật", "Thân cây"], maps)
    people = [b for b in boxes if b.label == "Nhân vật"]
    assert len(people) == 3
    assert box_color("Bóng cá") == "#68B7FF"
    assert box_color("Khúc gỗ") == "#FFCF72"


def test_inference_candidates_thresholds_and_pickup_hud_gate(tmp_path, monkeypatch):
    thresholds = [0.65] * N
    tap_f_idx = COLUMNS.index("tap:f")
    w_idx = COLUMNS.index("w")
    thresholds[tap_f_idx] = 0.50
    meta = {
        "version": 1,
        "kind": "mobile",
        "columns": COLUMNS,
        "length": 8,
        "fps": 10,
        "size": 224,
        "scale": 120.0,
        "enabled": [i in (w_idx, tap_f_idx) for i in range(N)],
        "thresholds": thresholds,
        "require_pickup_hud": True,
        "mouse_axes": [True, True],
        "pilot": True,
    }
    (tmp_path / "metadata.json").write_text(json.dumps(meta), encoding="utf8")
    logits = np.full((1, N), -4.0, dtype=np.float32)
    logits[0, w_idx] = 2.0
    logits[0, tap_f_idx] = 0.2  # sigmoid ~ 0.55 >= 0.50 custom threshold
    fake_session = Mock()
    fake_session.get_providers.return_value = ["CPUExecutionProvider"]
    fake_session.run.return_value = [logits, np.zeros((1, 2), np.float32)]
    monkeypatch.setattr("ai.inference.session", lambda *a, **kw: fake_session)

    policy = Inference(tmp_path)
    frame = textured_frame(3)
    for _ in range(8):
        raw = policy.predict(frame, Action())
    assert "w" in raw.held and "f" in raw.taps
    assert len(policy.candidates) == 2
    assert policy.candidates[0][0] == "Giữ W"

    # Without HUD Nhặt, refine strips spurious tap:f
    gated, note = policy.refine(raw, (), "Cảnh chơi", has_detector=True)
    assert "f" not in gated.taps and "w" in gated.held and "HUD Nhặt" in note

    # With HUD Nhặt present, tap:f is preserved
    kept, note2 = policy.refine(
        raw, (Box("HUD Nhặt", (0.5, 0.5, 0.6, 0.6), 0.91),), "Cảnh chơi", True
    )
    assert "f" in kept.taps and note2 == ""

    # Non-play scene suppresses all control predictions
    blocked, note3 = policy.refine(raw, (), "Bản đồ M", True)
    assert blocked == Action() and "Bản đồ M" in note3


def test_offline_replay_never_creates_input_device_and_rejects_holdout(
    tmp_path, monkeypatch
):
    session_dir = dataset(tmp_path / "clip", n=10)
    for i in range(10):
        Image.fromarray(textured_frame(10 + i)).save(session_dir / f"{i}.jpg")

    (tmp_path / "holdout").mkdir()
    locked_dir = dataset(tmp_path / "locked_clip", n=10)
    (tmp_path / "holdout" / "locked_clip.txt").write_text("reserved", encoding="utf8")

    desktop = Desktop()
    desktop.WindowsInput = Mock(
        side_effect=AssertionError("Observation replay must never touch WindowsInput")
    )
    rt = Runtime(desktop)

    with pytest.raises(ValueError, match="holdout"):
        rt.replay(locked_dir, tmp_path, Preferences(), False)

    fake_policy = Mock(spec=Inference)
    fake_policy.fps = 10
    fake_policy.provider = "CPUExecutionProvider"
    fake_policy.icon = ""
    fake_policy.candidates = (("Giữ W", 0.91), ("Nhấn F", 0.44))
    fake_policy.frames = []
    fake_policy.history = []
    fake_policy.predict.return_value = Action(
        held=frozenset({"w"}), taps=frozenset({"f"})
    )
    fake_policy.refine.return_value = (Action(held=frozenset({"w"})), "Lọc nhấn F")
    monkeypatch.setattr("controller.agent_runner.Inference", lambda *a: fake_policy)

    fake_det = Mock()
    fake_det.regions = SimpleNamespace(labels=["Nhân vật", "Thân cây"])
    fake_det.patterns = []
    fake_det.names = []
    fake_det.detect.return_value = (
        Box("Nhân vật", (0.44, 0.35, 0.56, 0.80), 0.98),
        Box("Thân cây", (0.20, 0.30, 0.32, 0.76), 0.93),
    )
    monkeypatch.setattr("controller.agent_runner.Detector", lambda: fake_det)

    try:
        rt.replay(session_dir, tmp_path, Preferences(), False)
        deadline = time.monotonic() + 4
        while rt.agent.active and time.monotonic() < deadline:
            time.sleep(0.02)
        st = rt.agent.status
        assert not rt.agent.active and rt.agent.executor is None
        desktop.WindowsInput.assert_not_called()
        assert "#01" in st.objects and "#02" in st.objects
        assert "0 lệnh gửi" in st.recorded
        assert "Giữ W" in st.candidates
        assert st.preview
        with Image.open(io.BytesIO(base64.b64decode(st.preview))) as preview:
            assert preview.size[0] > 0 and preview.size[1] > 0
    finally:
        rt.close()


def test_home_replay_controls_and_round3_model_summary(tmp_path):
    async def scenario():
        page = Mock(window=SimpleNamespace(), width=1280, height=820)
        app = await build(page, Desktop(), preview=True)
        await page.on_resized(None)
        assert app.wide
        app.model.paths = {"r03": tmp_path}
        app.model.models.value = "r03"
        (tmp_path / "metadata.json").write_text(
            json.dumps(
                {
                    "kind": "mobile",
                    "pilot": True,
                    "self_f1": 0.473,
                    "tap_f1": 0.066,
                    "require_pickup_hud": True,
                    "metrics": [{"val": 0.21, "f1": 0.463, "mae": 1.24}],
                }
            ),
            encoding="utf8",
        )
        await app.model.summary()
        assert "0.473" in app.model.info.value
        assert "0.066" in app.model.info.value
        assert "HUD Nhặt" in app.model.info.value
        frame = Frame(
            0,
            "W",
            "UNKNOWN",
            "Chưa rõ",
            (),
            10,
            20,
            True,
            tracks=(
                SimpleNamespace(
                    label="Thân cây",
                    tag="Thân cây #02",
                    bounds=(0.2, 0.2, 0.35, 0.7),
                    score=0.95,
                ),
            ),
            context="Cảnh chơi · Thân cây #02 · Rìu",
        )
        rendered = draw(frame, (960, 540), (620, 380))
        assert rendered.size == (960, 540)
        await app.shutdown(None)

    asyncio.run(scenario())
