"""Exercise the real Windows adapter with every OS input call replaced."""

from unittest.mock import Mock

import pytest


@pytest.fixture
def device(monkeypatch):
    pytest.importorskip("win32gui")
    from controller import windows

    mouse = object.__new__(windows.WindowsInput)
    mouse.target = (18, 7)
    mouse.api = Mock()
    mouse.api.GetAsyncKeyState.return_value = 0
    mouse.api.SetCursorPos.return_value = True
    mouse.api.SendInput.return_value = 1
    monkeypatch.setattr(windows, "focus", lambda target: True)
    monkeypatch.setattr(windows.win, "WindowFromPoint", lambda pos: 18)
    monkeypatch.setattr(windows.win, "GetAncestor", lambda hwnd, level: hwnd)
    monkeypatch.setattr(windows.win, "GetCursorPos", Mock())
    monkeypatch.setattr(
        windows,
        "rect",
        lambda target: {"left": -1920, "top": 0, "width": 1920, "height": 1080},
    )
    return mouse, windows


def test_cursor_waits_for_delayed_sample_and_tolerates_small_jitter(device):
    mouse, windows = device
    windows.win.GetCursorPos.side_effect = [(-960, 540), (-733, 442), (-738, 439)]
    mouse.cursor(-736, 440)
    mouse.key("mouse_left", True)
    mouse.key("mouse_left", False)
    mouse.api.SetCursorPos.assert_called_once_with(-736, 440)
    assert mouse.api.SendInput.call_count == 2


def test_drift_before_press_cannot_click(device):
    mouse, windows = device
    windows.win.GetCursorPos.side_effect = [(-736, 440), (-960, 540)]
    mouse.cursor(-736, 440)
    with pytest.raises(OSError, match="lệch"):
        mouse.key("mouse_left", True)
    mouse.api.SendInput.assert_not_called()


@pytest.mark.parametrize("failure", ["denied", "drift", "focus", "covered"])
def test_cursor_stops_on_persistent_mismatch(device, monkeypatch, failure):
    mouse, windows = device
    windows.win.GetCursorPos.return_value = (-960, 540)
    if failure == "denied":
        mouse.api.SetCursorPos.return_value = False
    elif failure == "focus":
        monkeypatch.setattr(windows, "focus", lambda target: False)
    elif failure == "covered":
        monkeypatch.setattr(windows.win, "WindowFromPoint", lambda pos: 19)
    with pytest.raises(OSError) as error:
        mouse.cursor(-736, 440)
    expected = {
        "denied": "Windows",
        "drift": "lệch",
        "focus": "tiêu điểm",
        "covered": "che",
    }
    assert expected[failure] in str(error.value)
    assert mouse.api.SetCursorPos.call_count == int(failure in ("denied", "drift"))
    mouse.api.SendInput.assert_not_called()
