import json
import time
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from ai.audit import audit
from ai.geometry import Letterbox
from overlay.detection import Detector
from recorder.data import DataRecorder
from safety.planet import normalized
from tests.test_phase1 import Desktop
from tests.test_planet import screen


def test_buttons_and_yellow_patch_are_not_enough():
    img = screen()
    assert normalized(img) is not None
    img[317:339, 24:46] = 193
    img[324:332:2, 27:43:2] = 255
    assert normalized(img) is None


def test_hud_is_not_limited_by_world_order(tmp_path):
    rng = np.random.default_rng(7)
    for label in ["A", "HUD Nhặt", "HUD Rìu"]:
        sub = tmp_path / label
        sub.mkdir()
        for n in range(50 if label == "A" else 2):
            Image.fromarray(rng.integers(0, 255, (48, 60, 3), dtype=np.uint8)).save(
                sub / f"{n}.png"
            )
    det = Detector(tmp_path)
    try:
        assert sum(p[3] for p in det.patterns) == 4
        assert sum(not p[3] for p in det.patterns) == 96
    finally:
        det.close()


@pytest.mark.parametrize("shape", [(540, 960), (159, 353), (800, 640)])
def test_inverse_geometry(shape):
    geom = Letterbox.fit(shape)
    rgb = geom.apply(np.zeros((*shape, 3), np.uint8))
    assert rgb.shape == (256, 448, 3)
    box = (0.12, 0.22, 0.51, 0.97)
    assert geom.restore(geom.project(box)) == pytest.approx(box)
    assert geom.restore((0, 0, 1, 1)) == pytest.approx((0, 0, 1, 1))
    assert (rgb[0, 0] == 114).all()
    if geom.top:
        assert geom.restore((0, 0, 1, geom.top / 256)) is None


def test_record_short_tap_while_grabbing(tmp_path):
    desktop = Desktop()
    rec = DataRecorder(desktop, tmp_path)
    rec.configure((1, 1), 10)
    original = desktop.grab

    def grab(camera, rect):
        if rec.count == 0:
            rec.input("mouse_left", True)
            rec.input("mouse_left", False)
        return original(camera, rect)

    desktop.grab = Mock(side_effect=grab)
    rec.command("toggle")
    try:
        limit = time.monotonic() + 3
        while rec.count < 2 and time.monotonic() < limit:
            time.sleep(0.01)
    finally:
        rec.command("stop")
        rec.worker.join(2)
    log = next(tmp_path.glob("*/actions.jsonl"))
    first, second, *_ = map(json.loads, log.read_text().splitlines())
    assert "detail" not in first
    assert second["t_ms"] <= second["t_grab_start_ms"] <= second["t_grab_ms"]
    assert [e[2] for e in second["events"]] == [True, False]
    assert second["detail_rect"] == [340, 180, 660, 420]
    with Image.open(log.parent / second["detail"]) as crop:
        assert crop.size == (320, 240)
    stats = audit(log.parent)
    assert (
        stats["grab_p95_ms"] >= 0 and stats["event_to_nearest_grab_p95_ms"] is not None
    )
