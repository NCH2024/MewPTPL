import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import cv2 as cv
import numpy as np
import pytest
from PIL import Image

from config.preferences import Preferences
from controller.agent_runner import AgentRunner
from controller.input_executor import FULL, SEMI
from safety.nogo_zone import NoGoZoneBlocker
from safety.planet import PlanetLocator, normalized, player, scan, stitch
from tests.test_phase1 import Desktop
from ui.app import build


def screen(offset=0):
    rng = np.random.default_rng(123)
    terrain = rng.integers(10, 145, (270, 540, 3), dtype=np.uint8)
    img = cv.resize(terrain, (1080, 540))[:, offset : 960 + offset].copy()
    for x, y, h in ((35, 167, 7), (35, 328, 3), (917, 31, 14)):
        img[y - 7 : y - 7 + h, x - 7 : x + 7] = 255
    for x in range(469, 493, 4):
        img[235:243, x : x + 2] = 255
    img[253:265, 487:496] = [248, 150, 42]
    return img


def test_atlas_and_location():
    a, b = screen(), screen(100)
    assert normalized(a) is not None
    assert normalized(a[:, :600]) is None
    assert normalized(a * 0) is None
    assert player(a)
    extra = a.copy()
    extra[235:265, 669:696] = a[235:265, 469:496]
    assert player(extra) is None
    atlas = stitch([a, b])
    assert atlas.accepted == 2
    locator = PlanetLocator(atlas.image)
    p1, p2 = locator.locate(a), locator.locate(b)
    np.testing.assert_allclose(np.subtract(p2, p1), [100, 0], atol=2)
    assert locator.locate(a * 0) is None


def test_scan_rejects_unstable_frames_and_cancels(tmp_path):
    for i, image in enumerate([screen(), screen(90), screen(90), screen(90)]):
        Image.fromarray(image).save(tmp_path / f"{i * 4:04d}.jpg", quality=95)
        for j in range(1, 4):
            (tmp_path / f"{i * 4 + j:04d}.jpg").touch()
    cancel = threading.Event()
    assert len(scan([tmp_path], cancel, lambda _: None)) == 1
    cancel.set()
    with pytest.raises(InterruptedError):
        scan([tmp_path], cancel, lambda _: None)
    with pytest.raises(ValueError):
        stitch([])


@pytest.mark.parametrize("kind", ["blocked", "pass", "water", "farm"])
def test_no_live_commands_from_map(tmp_path, monkeypatch, kind):
    monkeypatch.setattr("config.preferences.PROFILES", tmp_path)
    frame = screen()
    stitch([frame]).image.save(tmp_path / "map.png")
    zone = {
        "name": "Garden",
        "kind": kind,
        "points": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
    }
    prefs = Preferences(layout="planet", reference="map.png", zones=[zone])
    blocker = NoGoZoneBlocker(prefs)
    decision = blocker.check(frame)
    assert decision.state == kind.upper()
    assert not decision.allowed
    assert blocker.check(frame * 0).state == "UNKNOWN"
    assert blocker.classify((70, 200)).state == "UNKNOWN"
    prefs.zones.append(dict(zone, kind="blocked"))
    assert NoGoZoneBlocker(prefs).check(frame).state == "BLOCKED"
    for mode in FULL, SEMI:
        with pytest.raises(ValueError, match="Dry-Run"):
            AgentRunner(Desktop()).start((1, 1), "model", mode, prefs)


@pytest.mark.parametrize("kind", ["blocked", "pass", "water", "farm"])
def test_planet_boundary_overlap_and_unseen(tmp_path, monkeypatch, kind):
    monkeypatch.setattr("config.preferences.PROFILES", tmp_path)
    atlas = Image.new("RGBA", (400, 400), "white")
    atlas.putpixel((201, 201), (0, 0, 0, 0))
    atlas.save(tmp_path / "map.png")
    zone = {
        "name": "test",
        "kind": kind,
        "points": [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]],
    }
    p = Preferences(layout="planet", reference="map.png", zones=[zone], buffer=0.05)
    b = NoGoZoneBlocker(p)
    assert b.classify((200, 200)).state == kind.upper()
    assert b.classify((201, 201)).state == "UNKNOWN"
    assert b.classify((90, 200)).state == "WARNING"
    assert b.classify((110, 200)).state == (
        "BLOCKED" if kind == "blocked" else "WARNING"
    )
    assert b.classify((70, 200)).state == "UNKNOWN"
    p.zones.append(dict(zone, name="other", kind="water"))
    assert NoGoZoneBlocker(p).classify((200, 200)).state == (
        "BLOCKED" if kind == "blocked" else "UNKNOWN"
    )


def test_draft_does_not_overwrite_settings(tmp_path, monkeypatch):
    monkeypatch.setattr("config.preferences.PROFILES", tmp_path)
    monkeypatch.setattr("ui.zones.PROFILES", tmp_path)

    async def scenario():
        app = await build(Mock(window=SimpleNamespace()), Desktop(), preview=True)
        z = app.zones
        panel = z.planet
        z.shot = Image.fromarray(screen())
        await panel.collect(SimpleNamespace(control=panel.add_map))
        assert panel.draft and not app.prefs.reference
        await panel.accept(None)
        assert app.prefs.layout == "planet"
        assert z.kind.visible
        for x, y in [(0.2, 0.2), (0.8, 0.8)]:
            await z.point(SimpleNamespace(local_x=x * z.width, local_y=y * z.height))
        await z.commit(None)
        panel.sample.value = "0"
        await panel.choose(None)
        assert z.result.state == "BLOCKED"
        assert app.home.mode.disabled
        await app.shutdown(None)

    asyncio.run(scenario())
