"""Local, version-independent user settings. Live mode is never persisted."""

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from config.settings import KEYS, ROOT

DATA = ROOT.parent / "data"
PROFILES = DATA / "safety_profiles"
MODELS = ROOT.parent / "models"
EXTERNAL = DATA / "external_images"
FILE = DATA / "preferences.json"
MOVES = ("w", "a", "s", "d")
BUTTONS = ("mouse_left", "mouse_right")
ZONE_TYPES = {
    "blocked": "Cấm tuyệt đối",
    "pass": "Chỉ đi qua",
    "water": "Chỉ tưới",
    "farm": "Được farm",
}
ALLOWED = (KEYS | set(BUTTONS)) - set(MOVES) - {"shift", "ctrl", "tab"}


@dataclass
class Preferences:
    dark: bool = True
    pin: bool = False
    overlay: bool = True
    overlay_boxes: bool = True
    alternate: bool = False
    fps: int = 8
    interval: float = 1.0
    threshold: float = 0.02
    pixel: int = 12
    reverse_ms: int = 350
    buffer: float = 0.06
    camera: str = "free"
    interactions: list = field(default_factory=lambda: ["e", "f", *BUTTONS])
    gain: float = 1.0
    # ROIs are fractions of the client. Polygons are fractions of the reference map.
    map_roi: list = field(default_factory=list)
    icon_roi: list = field(default_factory=list)
    layout: str = "fixed"
    reference: str = ""
    player: str = ""
    markers: list = field(default_factory=list)
    zones: list = field(default_factory=list)

    def validate(self):
        if not (
            5 <= self.fps <= 10
            and 0.5 <= self.interval <= 3
            and 0.001 <= self.threshold <= 0.2
            and 1 <= self.pixel <= 60
            and 100 <= self.reverse_ms <= 500
            and 0.01 <= self.buffer <= 0.3
            and 0.1 <= self.gain <= 3
        ):
            raise ValueError("Thông số ngoài giới hạn")
        if (
            not set(self.interactions) <= ALLOWED
            or self.camera not in ("free", "right", "off")
            or self.layout not in ("fixed", "moving", "planet")
        ):
            raise ValueError("Cấu hình điều khiển không hợp lệ")
        if self.reference:
            asset(self.reference)
        if self.player:
            asset(self.player)
        for box in (self.map_roi, self.icon_roi):
            if box and not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                raise ValueError("Vùng ảnh không hợp lệ")
        for marker in self.markers:
            asset(marker["file"])
            if not marker["name"] or (
                marker.get("anchor") is not None
                and (
                    len(marker["anchor"]) != 2
                    or not all(0 <= c <= 1 for c in marker["anchor"])
                )
            ):
                raise ValueError("Mốc không hợp lệ")
        for zone in self.zones:
            if (
                not zone["name"]
                or zone.get("kind", "blocked") not in ZONE_TYPES
                or (
                    self.layout != "planet" and zone.get("kind", "blocked") != "blocked"
                )
                or len(zone["points"]) < 3
                or not all(0 <= x <= 1 and 0 <= y <= 1 for x, y in zone["points"])
            ):
                raise ValueError("Đa giác không hợp lệ")

    def save(self, path=FILE):
        self.validate()
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".json.tmp")
        temp.write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf8"
        )
        temp.replace(path)

    @classmethod
    def load(cls, path=FILE):
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf8"))
        obj = cls(**{f.name: raw[f.name] for f in fields(cls) if f.name in raw})
        obj.validate()
        return obj


def asset(name):
    if not name or Path(name).name != name or not name.endswith(".png"):
        raise ValueError("Cần ảnh hiệu chỉnh hợp lệ")
    return PROFILES / name
