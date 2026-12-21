import threading
import time
from unittest.mock import Mock

import pytest

from ai.inference import Action
from config.preferences import Preferences
from controller.input_executor import FULL, SEMI, InputExecutor, filtered
from controller.runtime import Runtime
from safety.nogo_zone import Decision
from tests.test_phase1 import Desktop

SAFE = Decision("SAFE", "")
GO = Action(frozenset(("e", "w", "mouse_left")), frozenset({"tab"}), (30, 10))


def test_modes_and_safety():
    prefs = Preferences()
    assert filtered(GO, FULL, prefs, SAFE) == GO
    semi = filtered(GO, SEMI, prefs, SAFE)
    assert semi.held == {"e", "mouse_left"} and semi.mouse == (0, 0)
    for state in ("UNKNOWN", "WARNING", "BLOCKED", "STUCK", "EMERGENCY"):
        decision = Decision(state, "")
        assert filtered(GO, FULL, prefs, decision) == Action()


def executor():
    backend = Mock()
    backend.down.return_value = False
    return InputExecutor(backend, lambda: True, threading.Event())


def test_kill_switch():
    rt = Runtime(Desktop())
    ex = rt.agent.executor = executor()
    ex.apply(GO, SAFE, time.monotonic())
    assert len(ex.owned) == 4
    rt.command("stop")
    assert not ex.owned and ex.stop.is_set()
    ex.apply(GO, SAFE, time.monotonic())
    assert not ex.owned
    assert ex.backend.key.call_count == 8


@pytest.mark.parametrize("failure", ["focus", "stale", "watchdog"])
def test_failsafe(failure):
    ex = executor()
    ex.apply(GO, SAFE, time.monotonic())
    if failure == "watchdog":
        ex.heartbeat -= 1
        ex.watch()
    else:
        ex.focus = lambda: failure != "focus"
        ex.apply(GO, SAFE, time.monotonic() - (1 if failure == "stale" else 0))
    assert not ex.owned and ex.stop.is_set()


def test_dry_run_no_backend(monkeypatch):
    rt = Runtime(Desktop())
    rt.rec.configure((1, 2), 8)
    net = Mock(fps=10, provider="CPU", icon="")
    net.predict.return_value = GO
    monkeypatch.setattr("controller.agent_runner.Inference", lambda *args: net)
    rt.start("model", "Dry-Run", Preferences(), False)
    limit = time.monotonic() + 2
    while rt.agent.status.prediction == "—" and time.monotonic() < limit:
        time.sleep(0.02)
    assert "W" in rt.agent.status.prediction
    assert rt.agent.executor is None
    rt.close()


@pytest.mark.parametrize("mode", [SEMI, FULL])
def test_pilot_cannot_create_input_backend(monkeypatch, mode):
    rt = Runtime(Desktop())
    rt.desktop.WindowsInput = Mock()
    rt.rec.configure((1, 2), 8)
    monkeypatch.setattr(
        "controller.agent_runner.Inference", lambda *args: Mock(pilot=True)
    )
    monkeypatch.setattr("controller.agent_runner.SafetyManager", lambda prefs: Mock())
    prefs = Preferences(
        reference="ref.png", map_roi=[0, 0, 0.5, 0.5], player="p.png", zones=[{}]
    )
    rt.start("model", mode, prefs, False)
    rt.agent.thread.join(2)
    assert "Dry-Run" in rt.agent.status.message
    rt.desktop.WindowsInput.assert_not_called()
    rt.close()


def test_second_check_vetoes_ai(monkeypatch):
    rt = Runtime(Desktop())
    mock_input = Mock()
    rt.desktop.WindowsInput = lambda target: mock_input
    rt.rec.configure((1, 2), 8)
    net = Mock(fps=10, provider="CPU", icon="", pilot=False)
    net.predict.return_value = GO
    safety = Mock()
    safety.check.return_value = SAFE
    safety.blocker.check.return_value = Decision("BLOCKED", "Cây")
    monkeypatch.setattr("controller.agent_runner.Inference", lambda *args: net)
    monkeypatch.setattr("controller.agent_runner.SafetyManager", lambda prefs: safety)
    prefs = Preferences(
        reference="ref.png", map_roi=[0, 0, 0.5, 0.5], player="p.png", zones=[{}]
    )
    rt.start("model", FULL, prefs, False)
    rt.agent.thread.join(2)
    assert not rt.agent.active
    assert rt.agent.status.safety == "BLOCKED"
    mock_input.key.assert_not_called()
    mock_input.move.assert_not_called()


def test_interrupt_recovery():
    rt = Runtime(Desktop())
    agent = rt.agent
    ex = agent.executor = executor()
    agent.stop = ex.stop
    safety = Mock(attempts=1)
    safety.check.side_effect = [
        Decision("SAFE", "", clearance=3),
        Decision("WARNING", "Hoa"),
    ]
    assert not agent.recover(
        None, (0, 0, 96, 72), lambda: True, Preferences(), safety, {"w"}
    )
    assert not ex.owned
    assert [c.args for c in ex.backend.key.call_args_list] == [
        ("s", True),
        ("s", False),
    ]
    ex.backend.move.assert_not_called()


def test_refuse_uncalibrated():
    rt = Runtime(Desktop())
    rt.rec.configure((1, 2), 8)
    with pytest.raises(ValueError, match="hiệu chỉnh"):
        rt.start("model", SEMI, Preferences(), False)
    assert not rt.agent.active


def test_manual_key_untouched():
    ex = executor()
    ex.backend.down.side_effect = lambda k: k == "e"
    ex.apply(GO, SAFE, time.monotonic())
    ex.abort()
    assert all(c.args[0] != "e" for c in ex.backend.key.call_args_list)


def test_camera_buttons():
    prefs = Preferences(camera="right", gain=2)
    result = filtered(GO, FULL, prefs, SAFE)
    assert "mouse_right" in result.held and result.mouse == (60, 20)
    assert "mouse_right" not in filtered(GO, SEMI, prefs, SAFE).held
    assert not filtered(Action(frozenset({"a", "d"})), FULL, prefs, SAFE).held
