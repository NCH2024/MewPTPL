import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from ai.inference import Action
from config.preferences import Preferences
from controller.input_executor import DRY
from controller.runtime import Runtime
from overlay.detection import Box, Detector, decode_regions, suppress
from overlay.render import Frame, Placement, draw, prediction_line, rectangles
from tests.test_phase1 import Desktop
from ui.app import build


def test_region_classes_overlap_and_separate_trunks():
    maps = np.zeros((4, 32, 56), np.float32)
    maps[0, 11:24, 24:30] = 0.99
    maps[0, 15:21, 12:15] = 0.99
    maps[1, 12:26, 15:40] = 1
    maps[2, 10:25, 2:8] = 1
    maps[2, 10:25, 11:17] = 1
    maps[2, 14:16, 8:11] = 0.86
    maps[3, 14:20, 24:29] = 0.99
    boxes = decode_regions(["Nhân vật", "Luống hoa", "Thân cây", "Tre"], maps)
    assert sorted(b.label for b in boxes) == sorted(
        ["Nhân vật", "Luống hoa", "Thân cây", "Thân cây"]
    )
    assert next(b for b in boxes if b.label == "Nhân vật").bounds == (
        24 / 56,
        11 / 32,
        30 / 56,
        24 / 32,
    )
    maps[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        decode_regions(["a", "b", "c", "d"], maps)


def test_region_model_uses_rgb_and_clears_without_evidence(monkeypatch, tmp_path):
    folder = tmp_path / "regions"
    folder.mkdir()
    (folder / "objects.json").write_text(
        json.dumps({"size": [448, 256], "labels": ["Nhân vật"]}), encoding="utf8"
    )
    net = Mock()
    monkeypatch.setattr("overlay.detection.session", lambda path: net)
    maps = np.zeros((1, 1, 32, 56), np.float32)
    maps[0, 0, 8:18, 24:30] = 0.99
    net.run.return_value = [maps]
    image = np.zeros((360, 640, 3), np.uint8)
    image[:150, :, 0] = 255
    detector = Detector(tmp_path)
    try:
        assert detector.detect(image)[0].label == "Nhân vật"
        tensor = net.run.call_args.args[1]["frames"]
        assert tensor.shape == (1, 3, 256, 448)
        assert tensor[0, 0, 0, 0] > 0 > tensor[0, 2, 0, 0]
        assert not detector.detect(image * 0)
        net.run.assert_called_once()
        maps[:] = 0
        assert not detector.detect(image)
    finally:
        detector.close()


def test_region_training_respects_holdout(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from ai import train_objects

    monkeypatch.setattr(train_objects, "ROOT", tmp_path)
    (tmp_path / "holdout").mkdir()
    (tmp_path / "holdout" / "locked.txt").touch()
    path = tmp_path / "train.json"
    for image in ["locked/frame.jpg", "../other/frame.jpg", "locked/nested/image.jpg"]:
        path.write_text(
            json.dumps({"items": [{"image": image, "boxes": []}], "labels": ["Tre"]}),
            encoding="utf8",
        )
        with pytest.raises(ValueError, match="reserved"):
            train_objects.load_labels(path)


def test_visual_matches_follow_object_and_release_blank(tmp_path):
    folder = tmp_path / "Hoa"
    folder.mkdir()
    patch = np.random.default_rng(51).integers(0, 255, (48, 60, 3), dtype=np.uint8)
    Image.fromarray(patch).save(folder / "sample.png")
    detector = Detector(tmp_path)
    try:
        assert detector.patterns
        image = np.zeros((540, 960, 3), np.uint8)
        assert detector.detect(image) == ()
        for x in (150, 600):
            image[:] = 0
            image[240:288, x : x + 60] = patch
            boxes = detector.detect(image)
            assert len(boxes) == 1
            assert boxes[0].label == "Hoa" and boxes[0].score > 0.99
            assert rectangles(boxes, (1920, 1080)) == [(2 * x, 480, 2 * x + 120, 576)]
        assert detector.detect(image * 0) == ()
    finally:
        detector.close()


def test_name_matches_over_a_different_background(tmp_path):
    folder = tmp_path / "HUD Tên"
    folder.mkdir()
    sample = np.zeros((15, 30, 3), np.uint8)
    sample[2:11, 3:26:5] = [255, 245, 173]
    sample[3:5, 10:27] = [255, 245, 173]
    Image.fromarray(sample).save(folder / "tag.png")
    detector = Detector(tmp_path)
    try:
        screen = np.full((540, 960, 3), [35, 80, 115], dtype=np.uint8)
        assert not detector.detect(screen)
        screen[190:205, 465:495][sample[:, :, 0] > 0] = [246, 220, 161]
        boxes = detector.detect(screen)
        assert rectangles(boxes, (960, 540)) == [(465, 190, 495, 205)]
    finally:
        detector.close()


def test_popup_avoids_mouse_and_does_not_cover_object():
    size = (1280, 720)
    layout = Placement()
    x, y = layout.choose(size, (640, 360), (), 0)
    assert layout.choose(size, (x + 30, y + 20), (), 0.2) != (x, y)
    box = Box("HUD Nhặt", (0.01, 0.76, 0.21, 0.91), 0.91)
    assert layout.choose(size, (640, 360), (box,), 1) != (x, y)
    assert not layout.choose((200, 100), (0, 0), (), 2)
    assert suppress([box, Box("Other", box.bounds, 0.8)]) == (box,)
    action = Action(taps=frozenset({"f"}))
    assert "Nhặt" in prediction_line(action, (box,))
    assert "Nhặt" not in prediction_line(action, ())
    frame = Frame(0, "F", "UNKNOWN", "Chưa rõ", (box,), 10, 75, True)
    layer = draw(frame, size, (960, 520))
    assert layer.getpixel((640, 360)) == (0, 0, 0)
    assert layer.getpixel((990, 550)) != (0, 0, 0)


class Output:
    def __init__(self, *args):
        self.frame = None
        self.closed = False

    def start(self, camera):
        pass

    def check(self):
        pass

    def close(self):
        self.closed = True


def test_dry_run_publishes_and_stops_without_input(monkeypatch):
    rt = Runtime(Desktop())
    rt.rec.configure((1, 2), 10)
    output = Output()
    rt.desktop.GameOverlay = Mock(return_value=output)
    rt.desktop.WindowsInput = Mock()
    policy = Mock(fps=10, provider="CPU", icon="", pilot=True)
    policy.predict.return_value = Action(held=frozenset({"w"}))
    monkeypatch.setattr("controller.agent_runner.Inference", lambda *a: policy)
    detect = Mock()
    detect.detect.return_value = (Box("Hoa", (0.2, 0.2, 0.4, 0.5), 0.88),)
    monkeypatch.setattr("controller.agent_runner.Detector", lambda: detect)
    rt.start("pilot", DRY, Preferences(), False)
    end = time.monotonic() + 2
    try:
        while output.frame is None and time.monotonic() < end:
            time.sleep(0.01)
        assert output.frame.boxes == detect.detect.return_value
        assert output.frame.prediction == "W"
        rt.command("stop")
        rt.agent.thread.join(1)
        assert output.closed and not rt.agent.active
        rt.desktop.WindowsInput.assert_not_called()
        detect.close.assert_called_once()
    finally:
        rt.close()


def test_capture_rejects_overlay_feedback(monkeypatch):
    pytest.importorskip("win32gui")
    from overlay import live

    native = Mock()
    monkeypatch.setattr(live, "Window", lambda: native)
    desktop = Mock()
    desktop.grab.return_value = Image.new("RGB", (20, 12), live.PROBE)
    overlay = live.GameOverlay(
        desktop,
        {"left": -500, "top": 4, "width": 960, "height": 540},
        lambda: True,
        threading.Event(),
    )
    try:
        with pytest.raises(RuntimeError, match="Ảnh chụp chứa lớp nổi"):
            overlay.start(None)
    finally:
        overlay.close()
    native.exclude.assert_called_once()
    native.close.assert_called_once()


def test_home_minimizes_only_for_active_overlay():
    async def scenario():
        page = Mock(window=SimpleNamespace())
        desktop = Desktop()
        desktop.GameOverlay = Mock()
        app = await build(page, desktop, preview=True)
        app.preview = False
        app.prefs.pin = True
        app.model.selected = Mock(return_value="pilot")
        app.runtime.rec.target = (1, 2)
        app.runtime.agent.thread = Mock()
        app.runtime.start = Mock()
        app.runtime.agent.thread.is_alive.return_value = False
        app.runtime.start.side_effect = lambda *args: setattr(
            app.runtime.agent.thread.is_alive, "return_value", True
        )
        await app.home.launch(None)
        assert page.window.minimized and not page.window.always_on_top
        app.runtime.agent.thread.is_alive.return_value = False
        app.sync()
        assert not page.window.minimized and page.window.always_on_top
        await app.shutdown(None)

    asyncio.run(scenario())
