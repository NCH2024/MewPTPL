import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image

from config.preferences import Preferences
from tests.test_phase1 import Desktop
from tests.test_safety import texture
from ui.app import build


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
