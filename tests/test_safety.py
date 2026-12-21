import cv2
import numpy as np
import pytest
from PIL import Image

from config.preferences import Preferences
from safety.localization import Localizer
from safety.nogo_zone import NoGoZoneBlocker
from safety.safety_manager import SafetyManager
from safety.stuck_detector import StuckDetector


def texture(size=300):
    return np.random.default_rng(8).integers(0, 255, (size, size), dtype=np.uint8)


def test_moving_noise_and_reset():
    a = np.repeat(texture()[:, :, None], 3, axis=2)
    detector = StuckDetector()
    assert not detector.update(a, 0, True)
    assert not detector.update(a, 0.9, True)
    assert detector.update(a, 1, True)
    assert detector.update(a.clip(0, 253) + 1, 2, True)
    assert not detector.update(255 - a, 3, True)
    assert not detector.update(a, 4, False)
    assert not detector.update(a, 5, True)


@pytest.fixture
def setup_map(tmp_path, monkeypatch):
    monkeypatch.setattr("config.preferences.PROFILES", tmp_path)
    ref = texture()
    Image.fromarray(ref).save(tmp_path / "map.png")
    Image.fromarray(ref[140:160, 140:160]).save(tmp_path / "p.png")
    prefs = Preferences(
        reference="map.png",
        player="p.png",
        map_roi=[0, 0, 0.5, 0.5],
        zones=[
            {"name": "Hoa", "points": [[0.6, 0.4], [0.9, 0.4], [0.9, 0.8], [0.6, 0.8]]}
        ],
    )
    frame = np.tile(ref, (2, 2))
    return prefs, cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)


def test_zone_and_edges(setup_map):
    prefs, frame = setup_map
    b = NoGoZoneBlocker(prefs)
    assert b.check(frame).allowed
    for p in [(180, 150), (220, 140)]:
        assert b.classify(p).state == "BLOCKED"
    assert b.classify((170, 150)).turn_back
    assert not b.classify((170, 150)).allowed
    assert b.check(frame * 0).state == "UNKNOWN"
    assert not b.classify(None).allowed


def test_marker_priority(setup_map, tmp_path):
    prefs, frame = setup_map
    Image.fromarray(frame[40:90, 30:90]).save(tmp_path / "m.png")
    prefs.markers = [{"file": "m.png", "name": "Mốc"}]
    safety = SafetyManager(prefs)
    assert safety.check(frame, 0, True).state == "BLOCKED"
    assert safety.check(frame, 2, True).marker_box
    prefs.reference = ""
    assert not NoGoZoneBlocker(prefs).check(frame * 0).allowed


@pytest.mark.parametrize("angle", [0, 25])
def test_moving_map(angle):
    ref = texture(500)
    matrix = cv2.getRotationMatrix2D((250, 250), angle, 1)
    mini = cv2.warpAffine(ref, matrix, (500, 500))[80:380, 110:410].copy()
    player = texture(18)
    mini[141:159, 141:159] = player
    loc = Localizer(ref, player, "moving")
    expected = cv2.invertAffineTransform(matrix) @ np.array([260, 230, 1])
    np.testing.assert_allclose(loc.locate(mini), expected, atol=3)
    assert loc.locate(mini * 0) is None


def test_landmark_occluded(setup_map, tmp_path):
    prefs, frame = setup_map
    prefs.zones = []
    anchor = NoGoZoneBlocker(prefs).anchor(frame)
    assert anchor == [0.5, 0.5]
    Image.fromarray(texture(43)).save(tmp_path / "m.png")
    prefs.markers = [{"file": "m.png", "name": "Mốc", "anchor": anchor}]
    assert NoGoZoneBlocker(prefs).check(frame).state == "BLOCKED"
    prefs.markers[0]["anchor"] = None
    assert NoGoZoneBlocker(prefs).check(frame).state == "UNKNOWN"


def test_duplicate_player(setup_map):
    prefs, frame = setup_map
    frame[75:95, 75:95] = frame[140:160, 140:160]
    assert NoGoZoneBlocker(prefs).check(frame).state == "UNKNOWN"
