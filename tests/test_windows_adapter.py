"""Exercise hook dispatch and INPUT fields with no real Windows calls."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


@pytest.fixture
def windows(monkeypatch):
    for name in ("pynput", "win32gui", "win32process"):
        monkeypatch.setitem(sys.modules, name, Mock())
    path = Path(__file__).resolve().parents[1] / "controller" / "windows.py"
    spec = importlib.util.spec_from_file_location("test_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_hotkeys(windows):
    rt = Mock()
    hooks = windows.Hooks(rt)
    for name in ["f9", "f8", "f10"]:
        key = SimpleNamespace(name=name)
        hooks.key(key, True)
        hooks.key(key, True)
        hooks.key(key, False)
    assert rt.command.call_args_list == [call("toggle"), call("pause"), call("stop")]
    hooks.key(SimpleNamespace(vk=87), True)
    rt.input.assert_called_once_with(key="w", down=True)
    hooks.close()


def test_f10_fallback_without_listener(windows, monkeypatch):
    rt = Mock()
    hooks = windows.Hooks(rt)
    hooks.closed = Mock()
    hooks.closed.wait.side_effect = [False, False, False, True]
    key = Mock(side_effect=[False, True, True])
    monkeypatch.setattr(windows, "key_down", key)
    hooks.watch_stop()
    key.assert_called_with(0x79)
    rt.command.assert_called_once_with("stop")


def test_windows_record_state(windows, monkeypatch):
    monkeypatch.setattr(windows, "key_down", lambda vk: vk in {87, 1, 0x79, 77})
    windows.win.GetCursorPos.return_value = (5, 9)
    assert windows.input_state() == ({"w", "mouse_left"}, (5, 9))


def test_send_input_fields(windows):
    device = windows.WindowsInput.__new__(windows.WindowsInput)
    device.api = Mock()
    device.api.GetAsyncKeyState.return_value = 0
    device.send = Mock()
    device.key("tab", True)
    event = device.send.call_args.args[0]
    assert (event.type, event.ki.vk, event.ki.flags) == (1, 9, 0)
    device.key("tab", False)
    assert device.send.call_args.args[0].ki.flags == 2
    device.key("mouse_right", False)
    assert device.send.call_args.args[0].mi.flags == 16
    device.move(-30, 2)
    event = device.send.call_args.args[0]
    assert (event.type, event.mi.dx, event.mi.dy, event.mi.flags) == (0, -30, 2, 1)
    device.api.GetAsyncKeyState.return_value = 0x8000
    with pytest.raises(OSError):
        device.key("tab", True)
