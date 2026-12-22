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
from safety.map_transfer import transfer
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
    img[317:339, 24:46] = 40
    img[326:330, 29:41] = 255
    img[182:314, 23:48] = 40
    cv.circle(img, (35, 203), 12, (245, 200, 99), -1)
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


def test_coast_fallback_rejects_repeated_terrain_and_false_labels(monkeypatch):
    a = screen()
    a[:220] = (26, 59, 120)
    a[270:] = (206, 155, 60)
    for x in (322, 419, 591, 646):
        cv.circle(a, (x, 168 + x % 70), 14, (225, 192, 76), -1)
    atlas = stitch([a]).image
    monkeypatch.setattr("safety.planet.register", lambda *_: None)
    loc = PlanetLocator(atlas)
    np.testing.assert_allclose(loc.locate(a), np.subtract(player(a), (165, 55)), atol=2)
    repeated = Image.new("RGBA", (atlas.width * 2, atlas.height))
    repeated.paste(atlas)
    repeated.paste(atlas, (atlas.width, 0))
    assert PlanetLocator(repeated).locate(a) is None
    a[235:243, 469:493] = (229, 210, 158)
    assert player(a) is None


def test_transfer_rescales_zones_and_anchors_and_rejects_gaps():
    old = Image.fromarray(screen()).convert("RGBA")
    new = Image.new("RGBA", (1500, 920))
    new.paste(old.resize((1440, 810)), (30, 60))
    p = Preferences(
        layout="planet",
        reference="old.png",
        zones=[
            {
                "name": "Garden",
                "kind": "water",
                "points": [[0.4, 0.4], [0.6, 0.4], [0.5, 0.6]],
            }
        ],
        markers=[{"name": "Sign", "file": "sign.png", "anchor": [0.5, 0.5]}],
    )
    mapped = transfer(p, old, new)
    assert p.markers[0]["anchor"] == [0.5, 0.5]
    assert mapped.zones[0]["kind"] == "water"
    np.testing.assert_allclose(
        np.array(mapped.zones[0]["points"]) * new.size,
        np.array(p.zones[0]["points"]) * (1440, 810) + (30, 60),
        atol=2,
    )
    np.testing.assert_allclose(
        np.array(mapped.markers[0]["anchor"]) * new.size, (750, 465), atol=2
    )
    new.putpixel((750, 455), (0, 0, 0, 0))
    with pytest.raises(ValueError, match="chưa quét"):
        transfer(p, old, new)
    with pytest.raises(ValueError):
        transfer(p, old, Image.new("RGBA", old.size))


def test_confirm_and_reload_protected_map(tmp_path, monkeypatch):
    monkeypatch.setattr("config.preferences.PROFILES", tmp_path)
    monkeypatch.setattr("ui.zones.PROFILES", tmp_path)
    save = Preferences.save
    path = tmp_path / "prefs.json"
    monkeypatch.setattr(Preferences, "save", lambda p, path=path: save(p, path))

    async def scenario():
        app = await build(Mock(window=SimpleNamespace()), Desktop(), preview=True)
        z = app.zones
        panel = z.planet
        old = Image.fromarray(screen()).convert("RGBA")
        old.save(tmp_path / "old.png")
        app.prefs = Preferences(
            layout="planet",
            reference="old.png",
            zones=[{"name": "Garden", "points": [[0.3, 0.3], [0.7, 0.3], [0.5, 0.7]]}],
        )
        app.preview = False
        app.prefs.save()
        await z.load()
        panel.draft = Image.new("RGBA", (1080, 540))
        panel.draft.paste(old, (100, 0))
        await panel.accept(None)
        assert panel.confirm.visible and Preferences.load(path) == app.prefs
        confirm = SimpleNamespace(control=panel.confirm)
        app.prefs.zones[0]["name"] = "Changed"
        await panel.accept(confirm)
        assert app.prefs.reference == "old.png" and not panel.pending
        await panel.accept(None)
        assert panel.confirm.visible
        original = app.prefs
        await panel.accept(confirm)
        assert panel.draft is None and not app.runtime.busy
        assert Preferences.load(tmp_path / "old.previous.json") == original
        loaded = Preferences.load(path)
        assert loaded.reference != "old.png" and loaded.zones[0]["name"] == "Changed"
        assert NoGoZoneBlocker(loaded).classify((580, 240)).state == "BLOCKED"
        assert z.reference.size == (1080, 540)
        await app.shutdown(None)

    asyncio.run(scenario())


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
