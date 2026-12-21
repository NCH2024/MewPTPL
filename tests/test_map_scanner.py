"""No events leave the fake desktop, even in the end-to-end panel test."""

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import cv2 as cv
import numpy as np
import pytest

from controller.map_scanner import MapScanner, interrupted, read_tiles, slider
from safety.planet import stitch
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
        self.zoom = 245
        self.zoom_step = 15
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
        frame[182:314, 23:48] = 40
        cv.circle(frame, (35, self.zoom), 12, (245, 200, 99), -1)
        return frame

    def WindowsInput(self, target):
        return self

    def cursor(self, x, y):
        self.pos = x + 1040, y - 25
        assert 0 <= self.pos[0] < 960 and 0 <= self.pos[1] < 540
        if self.held and self.interrupt:
            self.interrupt()

    def key(self, key, down):
        self.events.append((key, down))
        if down:
            self.held.add(key)
            if key == "mouse_left":
                self.start = self.pos
            return
        self.held.remove(key)
        if key == "m":
            self.map_open = True
            return
        sx, sy = self.start
        dx, dy = self.pos[0] - sx, self.pos[1] - sy
        if sx == 35:
            assert sy in (169, 328) and (dx, dy) == (0, 0)
            self.zoom = max(
                201, min(294, self.zoom + (1 if sy == 328 else -1) * self.zoom_step)
            )
        else:
            self.x = max(0, min(460, self.x - dx))
            self.y = max(0, min(190, self.y - dy))

    def down(self, key):
        return key in self.held


@pytest.fixture
def scanner(tmp_path, monkeypatch):
    monkeypatch.setattr("controller.map_scanner.SCANS", tmp_path)
    monkeypatch.setattr("ui.planet.SCANS", tmp_path)
    return MapScanner(Globe(), (1, 2), FastCancel(), lambda msg: None)


def test_automatic_zoom_and_snake(scanner):
    game = scanner.desktop
    game.map_open = False
    shots = scanner.run()
    assert game.events[:2] == [("m", True), ("m", False)]
    assert game.events.count(("m", True)) == 1
    assert not game.held and game.zoom == 201
    assert (game.x, game.y) == (460, 190)
    saved = read_tiles(scanner.folder, scanner.cancel)
    assert all(slider(frame) == 201 for frame in saved)
    assert (scanner.folder / "overview.png").exists()
    assert not (scanner.folder / "actions.jsonl").exists()
    info = json.loads((scanner.folder / "scan.json").read_text())
    assert info["status"] == "swept"
    assert info["zoom_steps"][-1]["after"] == 201
    assert not info["error"] and not info["warning"]
    assert not interrupted(scanner.folder)
    assert len(saved) == len(shots) == 9
    assert [item["row"] for item in info["tiles"]] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert np.array_equal(saved[3][100:200, 400:550], game.world[225:325, 860:1010])
    atlas = stitch(saved)
    assert atlas.accepted == 9
    np.testing.assert_allclose(atlas.image.size, (1105, 565), atol=2)


def test_stalled_zoom_uses_only_stable_scale(scanner):
    scanner.desktop.zoom = 294
    scanner.desktop.zoom_step = 0
    shots = scanner.run(True)
    assert len(shots) == 9 and all(slider(frame) == 294 for frame in shots)
    info = json.loads((scanner.folder / "scan.json").read_text())
    assert len(info["zoom_steps"]) == 2
    assert info["warning"] and info["status"] == "swept"


def test_zoom_retries_observation_without_extra_clicks(scanner, monkeypatch):
    game = scanner.desktop
    game.zoom = 294
    game.zoom_step = 100
    original = game.grab
    delays = [None, 275, 241, 210]

    def transition(camera, box):
        frame = original(camera, box)
        if getattr(game, "pos", None) == (35, 169):
            frame[155:181, 20:50] = 0
        if game.zoom == 201 and delays:
            y = delays.pop(0)
            frame[182:314, 23:48] = 40
            if y is not None:
                cv.circle(frame, (35, y), 12, (245, 200, 99), -1)
        return frame

    monkeypatch.setattr(game, "grab", transition)
    monkeypatch.setattr(scanner, "sweep", lambda frame: None)
    scanner.run(True)
    assert game.events == [("mouse_left", True), ("mouse_left", False)]
    assert scanner.zoom == 201 and not delays


def test_f10_during_zoom_releases_mouse_and_records_cause(scanner, monkeypatch):
    game = scanner.desktop
    game.zoom = 294
    original = game.key

    def interrupt(key, down):
        original(key, down)
        if down:
            scanner.cancel.set()

    monkeypatch.setattr(game, "key", interrupt)
    with pytest.raises(InterruptedError):
        scanner.run(True)
    info = json.loads((scanner.folder / "scan.json").read_text())
    assert info["phase"] == "zoom_in" and info["error"] and not info["tiles"]
    assert not game.held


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
        scanner.run(False)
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
        scanner.run(False)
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
        panel.zoom.value = "keep"
        await panel.collect(SimpleNamespace(control=panel.auto))
        assert panel.draft and not rt.busy and not app.prefs.reference
        assert scanner.desktop.zoom == 245
        assert not any(name == "m" for name, _ in scanner.desktop.events)
        source = next(k for k in panel.sources if k.startswith("Quét "))
        assert (panel.sources[source] / "draft.png").exists()
        await panel.clear(None)
        panel.source.value = source
        await panel.collect(SimpleNamespace(control=panel.import_maps))
        assert panel.draft and len(panel.views) == 9
        await app.shutdown(None)

    asyncio.run(scenario())
