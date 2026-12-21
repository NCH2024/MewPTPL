from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from config.preferences import ZONE_TYPES, asset
from safety.localization import Localizer, crop, features, peak, read_gray, transform
from safety.planet import PlanetLocator, normalized, player


@dataclass(frozen=True)
class Decision:
    state: str
    reason: str
    position: tuple | None = None
    clearance: float = 0
    marker_box: tuple | None = None
    score: float = 0

    @property
    def allowed(self):
        return self.state == "SAFE"

    @property
    def turn_back(self):
        return self.state in ("WARNING", "BLOCKED")


class NoGoZoneBlocker:
    def __init__(self, prefs):
        prefs.validate()
        self.roi = prefs.map_roi
        self.planet = prefs.layout == "planet"
        self.localizer = None
        self.markers = []
        self.anchors = []
        for item in prefs.markers:
            template = read_gray(item["file"])
            if template.std() < 5 or min(template.shape) < 8:
                raise ValueError("Mốc thiếu chi tiết")
            self.markers.append((item["name"], template, features(template)))
            if item.get("anchor"):
                self.anchors.append((item["name"], item["anchor"]))
        self.zones = []
        if self.planet and prefs.reference:
            with Image.open(asset(prefs.reference)) as image:
                self.localizer = PlanetLocator(image.convert("RGBA"))
                self.w, self.h = image.size
        elif prefs.reference and prefs.player and self.roi:
            ref = read_gray(prefs.reference)
            self.localizer = Localizer(ref, read_gray(prefs.player), prefs.layout)
            self.h, self.w = ref.shape
        if self.localizer:
            self.margin = prefs.buffer * min(self.w, self.h)
            for z in prefs.zones:
                polygon = np.float32(z["points"]) * np.float32([self.w, self.h])
                if cv2.contourArea(polygon) < 5:
                    raise ValueError("Vùng cấm quá nhỏ")
                self.zones.append((z["name"], polygon, z.get("kind", "blocked")))

    def classify(self, pos):
        if pos is None or not self.localizer or not (self.zones or self.anchors):
            return Decision("UNKNOWN", "Cần xác nhận vị trí, vùng cấm hoặc mốc", pos)
        x, y = pos
        if self.planet and not (
            0 <= x < self.w and 0 <= y < self.h and self.localizer.mask[int(y), int(x)]
        ):
            return Decision("UNKNOWN", "Ngoài phần bản đồ đã quét")
        distance = min(x, y, self.w - x, self.h - y)
        if distance < 0:
            return Decision("UNKNOWN", "Ngoài bản đồ")
        nearby = "Biên bản đồ"
        permissions = []
        for name, poly, kind in self.zones:
            d = -cv2.pointPolygonTest(poly, (float(x), float(y)), True)
            if kind != "blocked":
                if d < -self.margin:
                    permissions.append((kind, name))
                elif abs(d) <= self.margin and abs(d) < distance:
                    distance, nearby = abs(d), name
                continue
            if d <= 0:
                return Decision("BLOCKED", name, pos)
            if d < distance:
                distance, nearby = d, name
        # A landmark may be occluded. Its registration position remains protected.
        for name, (u, v) in self.anchors:
            d = float(np.hypot(x - u * self.w, y - v * self.h)) - self.margin
            if d <= 0:
                return Decision("BLOCKED", name, pos)
            if d < distance:
                distance, nearby = d, name
        if distance <= self.margin:
            return Decision("WARNING", nearby, pos, distance / self.margin)
        if self.planet:
            # A map observation is never approval to send input, even on a farm.
            if len(permissions) != 1:
                return Decision("UNKNOWN", "Vùng chồng lấn hoặc chưa phân loại", pos)
            kind, name = permissions[0]
            return Decision(kind.upper(), f"{ZONE_TYPES[kind]} · {name}", pos)
        return Decision("SAFE", "Đã định vị", pos, distance / self.margin)

    def anchor(self, rgb):
        if not self.localizer:
            return None
        if self.planet:
            return None  # A gameplay landmark has no simultaneous M coordinates.
        pos = self.localizer.locate(
            crop(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), self.roi)
        )
        return [pos[0] / self.w, pos[1] / self.h] if pos else None

    def check(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        scene = None
        for name, template, kp in self.markers:
            for factor in (1.0, 0.8, 1.2):
                t = cv2.resize(template, None, fx=factor, fy=factor)
                score, box = peak(gray, t)
                if score >= 0.85:
                    return Decision("BLOCKED", name, marker_box=box, score=score)
            if len(kp[0]) >= 8:
                if scene is None:
                    scene = features(gray)
                matrix = transform(kp, scene, 8)
                if matrix is not None:
                    h, w = template.shape
                    corners = cv2.transform(
                        np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), matrix
                    )
                    return Decision(
                        "BLOCKED", name, marker_box=cv2.boundingRect(corners)
                    )
        if self.planet:
            frame = normalized(rgb)
            if frame is None:
                return Decision("UNKNOWN", "Chưa thấy bản đồ M · khóa lệnh")
            if not self.localizer:
                return Decision("UNKNOWN", "Chưa lưu bản đồ M làm bản đồ chính")
            pos = self.localizer.locate(frame)
            if not pos:
                if not player(frame):
                    return Decision(
                        "UNKNOWN",
                        "Đã thấy bản đồ M. Đưa nhân vật và tên vào giữa bản đồ.",
                    )
                return Decision(
                    "UNKNOWN",
                    "Đã thấy nhân vật. Kiểm tra mức zoom và địa hình trên bản đồ đã lưu.",
                )
            return self.classify(pos)
        pos = self.localizer.locate(crop(gray, self.roi)) if self.localizer else None
        return self.classify(pos)
