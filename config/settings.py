from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "datasets"
KEYS = set("wasdefqrcxz1234567890") | {"space", "tab", "shift", "ctrl"}
HOTKEYS = {"f9": "toggle", "f8": "pause", "f10": "stop"}
