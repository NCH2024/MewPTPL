"""No events leave the fake desktop, even in the end-to-end panel test."""

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import cv2 as cv
import numpy as np
import pytest

from controller.map_scanner import (
    MapScanner,
    interrupted,
    read_tiles,
    scan_rows,
    slider,
)
from safety.planet import normalized, stitch
from tests.test_phase1 import Desktop
from ui.app import build


class FastCancel(threading.Event):
    def wait(self, timeout=None):
        return self.is_set()


class Globe(Desktop):
    def __init__(self):
        self.world = cv.resize(
            np.random.default_rng(2).integers(5, 160, (390, 740, 3), dtype=np.uint8),
            (1480, 780),
        )
        self.x, self.y = 110, 50
        self.zoom = 201
        self.events = []
        self.held = set()
        self.interrupt = None
        self.map_open = True
        self.show_hud = True
        self.size = (960, 540)

    def rect(self, target):
        return {"width": self.size[0], "height": self.size[1], "left": -1040, "top": 25}

    def grab(self, camera, box):
        frame = self.world[self.y : self.y + 540, self.x : self.x + 960].copy()
        if not self.map_open:
            frame[:] = 0
            if self.show_hud:
                frame[414:442, 899:927] = 230
                for x, y in [(32, 517), (75, 517), (118, 517), (914, 455)]:
                    frame[y : y + 2, x - 6 : x + 6] = 255
            return frame
        for x, y, h in ((35, 167, 7), (35, 328, 3), (917, 31, 14)):
            frame[y - 7 : y - 7 + h, x - 7 : x + 7] = 255
        frame[317:339, 24:46] = 40
        frame[326:330, 29:41] = 255
        frame[182:314, 23:48] = 40
        # The game fills the track from the thumb down to its lower endpoint.
        frame[self.zoom : 295, 26:44] = (245, 200, 99)
        cv.circle(frame, (35, self.zoom), 12, (245, 200, 99), -1)
        cv.circle(frame, (35, self.zoom), 3, (210, 164, 53), -1)
        return frame

    def WindowsInput(self, target):
        return self

    def cursor(self, x, y):
        self.pos = x + 1040, y - 25
        assert 0 <= self.pos[0] < 960 and 0 <= self.pos[1] < 540
        if self.held and self.interrupt:
            self.interrupt()

    def key(self, key, down):
        assert key == "mouse_left"
        self.events.append((key, down))
        if down:
            self.held.add(key)
            if key == "mouse_left":
                self.start = self.pos
            return
        self.held.remove(key)
        sx, sy = self.start
        assert sx > 100
        self.x = max(0, min(460, self.x - (self.pos[0] - sx)))
        self.y = max(0, min(190, self.y - (self.pos[1] - sy)))

    def down(self, key):
        return key in self.held


@pytest.fixture
def scanner(tmp_path, monkeypatch):
    monkeypatch.setattr("controller.map_scanner.SCANS", tmp_path)
    monkeypatch.setattr("ui.planet.SCANS", tmp_path)
    return MapScanner(Globe(), (1, 2), FastCancel(), lambda msg: None)


@pytest.mark.parametrize("zoom", [203, 225, 247, 273, 288, 294])
def test_slider_with_filled_track(scanner, zoom):
    game = scanner.desktop
    game.zoom = zoom
    frame = game.grab(None, None)
    assert slider(frame) == zoom
    # Also check resampling a slightly cropped 1080p capture.
    resized = normalized(cv.resize(frame, (1919, 1079)))
    assert abs(slider(resized) - zoom) <= 1


def test_slider_rejects_missing_or_ambiguous_thumb(scanner):
    frame = scanner.desktop.grab(None, None)
    frame[182:314, 23:48] = 40
    frame[194:303, 26:44] = (245, 200, 99)
    assert slider(frame) is None
    for y in (203, 270):
        cv.circle(frame, (35, y), 13, (245, 200, 99), -1)
    assert slider(frame) is None
    frame[182:314, 23:48] = (245, 200, 99)
    assert slider(frame) is None


def test_unreadable_zoom_explains_failure_without_input(scanner, monkeypatch):
    game = scanner.desktop
    grab = game.grab

    def hidden(camera, box):
        frame = grab(camera, box)
        frame[182:314, 23:48] = 40
        return frame

    monkeypatch.setattr(game, "grab", hidden)
    with pytest.raises(RuntimeError, match="thanh zoom"):
        scanner.run()
    assert not game.events


def test_manual_zoom_and_snake(scanner):
    game = scanner.desktop
    shots = scanner.run()
    assert not game.held and game.zoom == 201
    assert (game.x, game.y) == (460, 190)
    # Two moves to reach the origin, eight between tiles. Only the four
    # unknown boundaries need one probe each when motion is reported on release.
    assert game.events.count(("mouse_left", True)) == 14
    saved = read_tiles(scanner.folder, scanner.cancel)
    assert all(slider(frame) == 201 for frame in saved)
    assert not (scanner.folder / "overview.png").exists()
    assert not (scanner.folder / "actions.jsonl").exists()
    info = json.loads((scanner.folder / "scan.json").read_text())
    assert info["status"] == "swept"
    assert info["zoom_mode"] == "manual" and info["slider_y"] == 201
    assert not info["error"]
    assert not interrupted(scanner.folder)
    assert len(saved) == len(shots) == 9
    assert [item["row"] for item in info["tiles"]] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert np.array_equal(saved[3][100:200, 400:550], game.world[225:325, 860:1010])
    rows = scan_rows(scanner.folder, len(saved))
    atlas = stitch(saved, rows=rows)
    assert atlas.accepted == 9
    np.testing.assert_allclose(atlas.image.size, (1105, 565), atol=2)


def test_clamped_drag_skips_edge_probe(scanner, monkeypatch):
    game = scanner.desktop
    game.x, game.y = 110, 50

    # Render continuously during a drag, with a short final step on each axis.
    def cursor(x, y):
        game.pos = x + 1040, y - 25
        if game.held:
            sx, sy = game.start
            game.x = max(0, min(308, game.x - (game.pos[0] - sx)))
            game.y = max(0, min(190, game.y - (game.pos[1] - sy)))
            game.start = game.pos

    monkeypatch.setattr(game, "cursor", cursor)
    shots = scanner.run()
    assert len(shots) == 9
    assert game.events.count(("mouse_left", True)) == 10
    assert (game.x, game.y) == (308, 190)
    assert not game.held


def test_sweep_handles_missing_features_and_validates_manifest(
    scanner, tmp_path, monkeypatch
):
    assert scan_rows(tmp_path, 2) == ()
    (tmp_path / "scan.json").write_text(
        json.dumps({"tiles": [{"file": "tile_001.png", "row": 0}]})
    )
    with pytest.raises(ValueError):
        scan_rows(tmp_path, 1)
    with pytest.raises(ValueError):
        scan_rows(tmp_path, 2)
    game = scanner.desktop
    shots = []
    for game.x, game.y in [(0, 0), (224, 0), (224, 124), (0, 124)]:
        shots.append(game.grab(None, None))
    # Recover the upper right even without any SIFT matches using image overlap.
    monkeypatch.setattr("safety.atlas.describe", lambda *args: None)
    atlas = stitch(shots, rows=(0, 0, 1, 1))
    assert atlas.accepted == 4
    assert atlas.image.size == (645 + 224, 375 + 124)
    assert atlas.image.getpixel((800, 40))[:3] == tuple(game.world[95, 965])


def test_gameplay_never_sends_m_or_clicks(scanner):
    game = scanner.desktop
    game.map_open = False
    with pytest.raises(RuntimeError):
        scanner.run()
    assert not game.events and scanner.folder is None


def test_scale_change_stops_before_next_drag(scanner):
    game = scanner.desktop
    game.interrupt = lambda: setattr(game, "zoom", 245)
    with pytest.raises(RuntimeError, match="Zoom"):
        scanner.run()
    assert not game.held
    assert game.events == [("mouse_left", True), ("mouse_left", False)]
    assert json.loads((scanner.folder / "scan.json").read_text())["error"]


@pytest.mark.parametrize("error", ["stop", "focus", "resize", "lost_map", "input"])
def test_release_even_on_error(scanner, error):
    game = scanner.desktop

    def interrupt():
        if error == "stop":
            scanner.cancel.set()
        elif error == "focus":
            game.active = False
        elif error == "resize":
            game.size = (1280, 720)
        elif error == "lost_map":
            game.map_open = False
        else:
            raise OSError("input")

    game.interrupt = interrupt
    with pytest.raises((OSError, RuntimeError)):
        scanner.run()
    assert game.events == [("mouse_left", True), ("mouse_left", False)]
    assert not game.held
    assert (
        json.loads((scanner.folder / "scan.json").read_text())["status"]
        == "interrupted"
    )


@pytest.mark.parametrize(
    "error", ["title", "ratio", "menu", "held", "timeout", "cancel"]
)
def test_no_mouse_on_unverified_screen(scanner, error):
    game = scanner.desktop
    if error == "title":
        game.windows = lambda: {(1, 2): "Not Petit Planet"}
    elif error == "ratio":
        game.size = (1080, 720)
    elif error == "menu":
        game.map_open = game.show_hud = False
    elif error == "held":
        game.held.add("mouse_right")
    elif error == "timeout":
        game.active = False
    else:
        scanner.cancel.set()
    with pytest.raises((ValueError, RuntimeError, OSError)):
        scanner.run()
    assert not game.events


def test_recover_partial_after_f10(scanner):
    def stop_at_two_tiles(msg):
        if len(scanner.tiles) == 2:
            scanner.cancel.set()

    scanner.progress = stop_at_two_tiles
    with pytest.raises(InterruptedError):
        scanner.run()
    assert interrupted(scanner.folder)
    scanner.cancel.clear()
    shots = read_tiles(scanner.folder, scanner.cancel)
    assert len(shots) == 2
    scanner.cancel.set()
    with pytest.raises(InterruptedError):
        stitch(shots, scanner.cancel)
    assert not scanner.desktop.held


def test_repeated_angle_and_bad_tile(scanner, tmp_path):
    scanner.folder = tmp_path
    frame = scanner.desktop.grab(None, None)
    scanner.save_tile(frame, 0)
    with pytest.raises(RuntimeError):
        scanner.save_tile(frame, 1)
    (tmp_path / "tile_000.png").write_bytes(b"broken")
    with pytest.raises(OSError):
        read_tiles(tmp_path, scanner.cancel)


def test_panel_scan_then_reload(scanner):
    async def scenario():
        app = await build(Mock(window=SimpleNamespace()), scanner.desktop, preview=True)
        app.preview = False
        rt = app.runtime
        rt.rec.target = scanner.target
        rt.cancel_map = scanner.cancel
        panel = app.zones.planet
        await panel.collect(SimpleNamespace(control=panel.auto))
        assert panel.draft and not rt.busy and not app.prefs.reference
        assert scanner.desktop.zoom == 201
        assert not any(name == "m" for name, _ in scanner.desktop.events)
        source = next(k for k in panel.sources if k.startswith("Quét "))
        assert (panel.sources[source] / "draft.png").exists()
        first = panel.draft
        await panel.clear(None)
        panel.source.value = source
        await panel.collect(SimpleNamespace(control=panel.reopen))
        assert panel.reopen.visible and panel.draft == first
        assert len(panel.views) == 9
        await panel.clear(None)
        await panel.collect(SimpleNamespace(control=panel.import_maps))
        assert panel.draft and len(panel.views) == 9
        assert panel.rows == (0, 0, 0, 1, 1, 1, 2, 2, 2)
        await app.shutdown(None)

    asyncio.run(scenario())
