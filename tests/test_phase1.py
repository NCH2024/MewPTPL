import json
import tempfile
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image

from recorder.data import DataRecorder
from ui.app import build


class Desktop:
    active = True
    capture = nullcontext
    Hooks = Mock()

    def focus(self, target):
        return self.active

    def rect(self, target):
        return (0, 0, 1000, 600)

    def grab(self, camera, rect):
        return Image.new("RGB", rect[2:], "green")

    def windows(self):
        return {(1, 2): "Petit Planet"}


class RecorderTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.rec = DataRecorder(Desktop(), Path(folder.name))
        self.addCleanup(self.finish)

    def finish(self):
        self.rec.command("stop")
        if self.rec.worker:
            self.rec.worker.join(2)
            self.assertFalse(self.rec.worker.is_alive())

    def test_focus_pause_inputs(self):
        r = self.rec
        r.start = time.perf_counter()
        r.stop.clear()
        r.input("w", True)
        r.input("w", True)
        r.input("tab", True)
        r.input("tab", False)
        r.input(pos=(10, 10))
        r.input("mouse_left", True, (17, 4))
        row = r.sample()
        self.assertEqual(row["keys"], ["mouse_left", "w"])
        self.assertEqual(len(row["events"]), 4)
        self.assertEqual(row["mouse"], [7, -6])
        self.assertEqual(r.sample()["events"], [])
        r.command("pause")
        self.assertIsNone(r.sample())
        r.command("pause")
        self.assertEqual(r.sample()["keys"], [])
        r.desktop.active = False
        r.input("e", True)
        self.assertIsNone(r.sample())
        r.desktop.active = True
        self.assertEqual(r.sample()["events"], [])

    def test_sessions(self):
        r = self.rec
        for action in ["stop", "toggle"]:
            r.configure((1, 2), 10)
            r.command("toggle")
            deadline = time.monotonic() + 3
            while r.count < 2 and time.monotonic() < deadline and not r.error:
                time.sleep(0.02)
            r.command(action)
            r.worker.join(2)
            self.assertFalse(r.error)
            self.assertGreaterEqual(r.count, 2)
        logs = list(r.root.glob("*/actions.jsonl"))
        self.assertEqual(len(logs), 2)
        for log in logs:
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertLess(rows[0]["t_ms"], rows[1]["t_ms"])
            for row in rows:
                with Image.open(log.parent / row["image"]) as img:
                    self.assertEqual(img.size, (900, 540))
                    img.verify()

    def test_recover_missing_input_and_ignore_duplicates(self):
        rec = self.rec
        rec.stop.clear()
        rec.start = time.perf_counter()
        rec.desktop.input_state = Mock(return_value=({"w"}, (20, 30)))
        rec.reconcile()
        rec.input("w", True)
        rec.reconcile()
        rec.desktop.input_state.return_value = ({"mouse_right"}, (22, 25))
        rec.reconcile()
        row = rec.sample()
        self.assertEqual(row["mouse"], [2, -5])
        self.assertEqual(row["keys"], ["mouse_right"])
        self.assertEqual(len(row["events"]), 3)
        self.assertEqual(rec.recovered, 3)
        rec.desktop.active = False
        rec.reconcile()
        self.assertFalse(rec.held)
        rec.desktop.active = True
        rec.command("pause")
        rec.reconcile()
        self.assertEqual(rec.desktop.input_state.call_count, 3)

    def test_no_polling_after_focus_loss(self):
        rec = self.rec
        rec.stop.clear()
        rec.desktop.focus = Mock(side_effect=[True, False])
        rec.desktop.input_state = Mock(return_value=({"e"}, (10, 10)))
        rec.reconcile()
        self.assertFalse(rec.held)
        self.assertFalse(rec.events)
        self.assertIsNone(rec.pos)

    def test_capture_failure(self):
        r = self.rec
        r.desktop.grab = Mock(side_effect=OSError("capture failed"))
        r.configure((1, 2), 8)
        r.command("toggle")
        r.worker.join(2)
        self.assertTrue(r.stop.is_set())
        self.assertEqual(r.error, "capture failed")

    def test_configuration(self):
        self.rec.command("toggle")
        self.assertTrue(self.rec.stop.is_set())
        with self.assertRaises(ValueError):
            self.rec.configure(1, 11)


class InterfaceTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_input_warning(self):
        app = await build(Mock(window=SimpleNamespace()), Desktop(), preview=True)
        app.runtime.rec.count = 40
        app.record.sync()
        self.assertTrue(app.record.warning.visible)
        app.runtime.rec.key_frames = 1
        app.record.sync()
        self.assertFalse(app.record.warning.visible)
        await app.shutdown(None)

    async def test_tabs(self):
        page = Mock(window=SimpleNamespace())
        await build(page, Desktop())
        bar = page.navigation_bar
        self.assertEqual(len(bar.destinations), 4)
        for i in range(4):
            bar.selected_index = i
            await bar.on_change(None)
            self.assertGreater(len(page.add.call_args.args[0].content.controls), 2)
        await page.on_disconnect(None)
