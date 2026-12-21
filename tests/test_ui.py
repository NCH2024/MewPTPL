import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image

from config.preferences import Preferences
from tests.test_phase1 import Desktop
from tests.test_safety import texture
from ui.app import build


def test_pilot_displays_replay_and_locks_mode(tmp_path):
    async def scenario():
        app = await build(Mock(window=SimpleNamespace()), Desktop(), preview=True)
        model = app.model
        model.paths = {"trial": tmp_path}
        model.models.value = "trial"
        meta = {"kind": "mobile", "metrics": [{"val": 0.1, "f1": 0.73, "mae": 2.0}]}
        file = tmp_path / "metadata.json"
        file.write_text(json.dumps({**meta, "pilot": True, "self_f1": 0.356}))
        await model.summary()
        assert "0.356" in model.info.value and "0.730" in model.info.value
        assert app.home.mode.value == "Dry-Run" and app.home.mode.disabled
        file.write_text(json.dumps(meta))
        await model.summary()
        assert not app.home.mode.disabled and "Camera" in model.info.value
        await app.shutdown(None)

    asyncio.run(scenario())


def test_resize_editor_and_draft_preserves_normalized_points():
    async def scenario():
        page = Mock(window=SimpleNamespace(), width=364, height=742)
        app = await build(page, Desktop(), preview=True)
        app.nav.selected_index = 2
        await app.render()
        z = app.zones
        from tests.test_planet import screen

        z.shot = Image.fromarray(screen())
        await z.planet.collect(SimpleNamespace(control=z.planet.add_map))
        z.reference = z.planet.draft
        z.tool.value = "rectangle"
        await z.switch(None)
        initial = z.width
        assert not app.wide
        await z.point(SimpleNamespace(local_x=z.width * 0.2, local_y=z.height * 0.4))
        for width, height in [(1920, 1009), (816, 620), (364, 742)]:
            page.width, page.height = width, height
            await page.on_resized(None)
            assert app.wide == (width > 800)
            assert (z.width > initial) == app.wide
            assert z.width == z.planet.preview.content.width
            assert z.height <= app.map_height + 0.01
            assert z.planet.draft_card.visible
        await z.point(SimpleNamespace(local_x=z.width * 0.8, local_y=z.height * 0.7))
        assert z.points == [[0.2, 0.4], [0.8, 0.7]]
        await app.shutdown(None)

    asyncio.run(scenario())


def test_calibration_and_theme(tmp_path, monkeypatch):
    monkeypatch.setattr("config.preferences.PROFILES", tmp_path)
    monkeypatch.setattr("ui.zones.PROFILES", tmp_path)

    async def scenario():
        page = Mock(window=SimpleNamespace())
        app = await build(page, Desktop(), preview=True)
        app.nav.selected_index = 2
        await app.render()
        z = app.zones
        z.shot = Image.fromarray(texture(300)).convert("RGB")

        async def choose(tool, points):
            z.tool.value = tool
            await z.switch(None)
            for x, y in points:
                await z.point(
                    SimpleNamespace(local_x=x * z.width, local_y=y * z.height)
                )
            assert not z.confirm.disabled
            await z.commit(None)

        await choose("map", [(0, 0), (1, 1)])
        await choose("player", [(0.46, 0.46), (0.54, 0.54)])
        await choose("rectangle", [(0.65, 0.45), (0.95, 0.75)])
        await z.test(None)
        assert z.result.allowed
        await choose("polygon", [(0.3, 0.3), (0.7, 0.3), (0.5, 0.7)])
        await z.test(None)
        assert z.result.state == "BLOCKED"
        assert len(app.prefs.zones) == 2
        app.model.dark.value = False
        await app.theme(None)
        assert not app.prefs.dark
        path = tmp_path / "prefs.json"
        app.prefs.save(path)
        assert Preferences.load(path) == app.prefs
        await app.shutdown(None)

    asyncio.run(scenario())
