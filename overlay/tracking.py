"""Scene classification, short-term object tracking and traceable context."""

from dataclasses import dataclass
from math import hypot

import numpy as np

from safety.planet import normalized

TOOLS = {
    "HUD Rìu": "Rìu",
    "HUD Tưới": "Tưới",
    "HUD Cần câu": "Cần câu",
    "HUD Vợt": "Vợt",
    "HUD Tay không": "Tay không",
}
PICKUPS = {"Khúc gỗ", "Mảnh gỗ"}
WATER = {"Bóng cá", "Phao câu"}
INSECTS = {"Bọ", "Côn trùng", "Bướm"}


@dataclass(frozen=True)
class TrackedObject:
    track_id: int
    label: str
    bounds: tuple
    score: float
    age: int = 1
    missed: int = 0

    @property
    def tag(self):
        return f"{self.label} #{self.track_id:02d}" if self.track_id else self.label


@dataclass(frozen=True)
class ContextSnapshot:
    scene: str
    tool: str
    prompt: str
    target: str
    summary: str
    tracks: tuple
    id_switches: int = 0


def box_color(label: str) -> str:
    if label.startswith("HUD ") or label in PICKUPS:
        return "#FFCF72"
    if label in WATER:
        return "#68B7FF"
    if label in INSECTS:
        return "#C98BFF"
    return "#5BF3CE"


def box_iou(a, b) -> float:
    l, t, r, d = a
    x, y, u, v = b
    inter = max(0.0, min(r, u) - max(l, x)) * max(0.0, min(d, v) - max(t, y))
    union = max(1e-6, (r - l) * (d - t) + (u - x) * (v - y) - inter)
    return inter / union


def center(bounds):
    l, t, r, b = bounds
    return ((l + r) * 0.5, (t + b) * 0.5)


def area(bounds):
    l, t, r, b = bounds
    return max(1e-6, (r - l) * (b - t))


def classify_scene(rgb: np.ndarray, boxes=(), keys=frozenset()) -> str:
    if rgb.size == 0:
        return "Chuyển cảnh"
    if normalized(rgb) is not None:
        return "Bản đồ M"
    sample = rgb[::4, ::4] if rgb.shape[0] >= 16 and rgb.shape[1] >= 16 else rgb
    if float(sample.std()) < 12.0 or float(sample.mean()) < 10.0:
        return "Chuyển cảnh"
    if {"tab", "q"} & set(keys) or any(b.label == "HUD Giải tán" for b in boxes):
        return "Menu"
    return "Cảnh chơi"


def choose_target(tracks, tool: str, prompt: str) -> str:
    players = [t for t in tracks if t.label == "Nhân vật" and t.missed == 0]
    anchor = center(players[0].bounds) if players else (0.5, 0.58)
    candidates = [t for t in tracks if t.label != "Nhân vật" and t.missed == 0]
    if not candidates:
        return "Chưa thấy mục tiêu"

    preferred = set()
    if prompt:
        preferred.update(PICKUPS | {"Luống hoa"})
    elif tool == "Rìu":
        preferred.update({"Thân cây", "Tre"})
    elif tool == "Tưới":
        preferred.add("Luống hoa")
    elif tool == "Cần câu":
        preferred.update(WATER)

    pool = [t for t in candidates if t.label in preferred] or candidates
    ranked = sorted(pool, key=lambda t: hypot(center(t.bounds)[0] - anchor[0], center(t.bounds)[1] - anchor[1]))
    best = ranked[0]
    best_dist = hypot(center(best.bounds)[0] - anchor[0], center(best.bounds)[1] - anchor[1])
    if len(ranked) > 1 and ranked[1].label == best.label:
        second_dist = hypot(
            center(ranked[1].bounds)[0] - anchor[0],
            center(ranked[1].bounds)[1] - anchor[1],
        )
        if abs(second_dist - best_dist) < 0.025:
            return f"Nhiều {best.label.lower()} gần nhau"
    return best.tag


class Tracker:
    """Short-term multi-object tracker that resets whenever the scene cuts."""

    def __init__(self, max_missed: int = 2, max_gap: float = 0.45):
        self.max_missed = max_missed
        self.max_gap = max_gap
        self.reset()

    def reset(self):
        self.next_id = 1
        self.active = []
        self.last_time = None
        self.last_scene = None
        self.switches = 0

    def update(self, boxes, rgb: np.ndarray | None = None, timestamp: float | None = None, keys=frozenset()):
        scene = "Cảnh chơi" if rgb is None else classify_scene(rgb, boxes, keys)
        if (
            scene != "Cảnh chơi"
            or (self.last_scene is not None and self.last_scene != "Cảnh chơi")
            or (
                timestamp is not None
                and self.last_time is not None
                and (timestamp < self.last_time or timestamp - self.last_time > self.max_gap)
            )
        ):
            self.active = []
            self.next_id = 1
        self.last_time = timestamp
        self.last_scene = scene

        hud = [
            TrackedObject(0, b.label, b.bounds, b.score)
            for b in boxes
            if b.label.startswith("HUD ")
        ]
        world = sorted(
            [b for b in boxes if not b.label.startswith("HUD ")],
            key=lambda b: -b.score,
        )

        if scene != "Cảnh chơi":
            return ContextSnapshot(
                scene=scene,
                tool="—",
                prompt="",
                target="Tạm dừng theo dõi",
                summary=f"{scene} · Đã xóa mã theo dõi",
                tracks=tuple(hud),
                id_switches=self.switches,
            )

        unmatched_tracks = set(range(len(self.active)))
        updated = []
        for det in world:
            best_idx = None
            best_score = 0.0
            dc = center(det.bounds)
            da = area(det.bounds)
            for idx in unmatched_tracks:
                prev = self.active[idx]
                if prev.label != det.label:
                    continue
                iou = box_iou(det.bounds, prev.bounds)
                pc = center(prev.bounds)
                dist = hypot(dc[0] - pc[0], dc[1] - pc[1])
                ratio = min(da, area(prev.bounds)) / max(da, area(prev.bounds))
                score = iou if iou >= 0.25 else (0.45 - dist if dist <= 0.12 and ratio >= 0.35 else 0.0)
                if score > best_score:
                    best_score = score
                    best_idx = idx
            if best_idx is not None:
                prev = self.active[best_idx]
                unmatched_tracks.remove(best_idx)
                if prev.missed > 0:
                    self.switches += 1
                if box_iou(det.bounds, prev.bounds) >= 0.45:
                    bounds = tuple(
                        0.65 * n + 0.35 * o for n, o in zip(det.bounds, prev.bounds)
                    )
                else:
                    bounds = det.bounds
                updated.append(
                    TrackedObject(
                        prev.track_id,
                        det.label,
                        bounds,
                        det.score,
                        prev.age + 1,
                        0,
                    )
                )
            else:
                tid = self.next_id
                self.next_id += 1
                updated.append(TrackedObject(tid, det.label, det.bounds, det.score, 1, 0))

        for idx in sorted(unmatched_tracks):
            prev = self.active[idx]
            if prev.missed + 1 <= self.max_missed:
                updated.append(
                    TrackedObject(
                        prev.track_id,
                        prev.label,
                        prev.bounds,
                        prev.score,
                        prev.age,
                        prev.missed + 1,
                    )
                )

        self.active = updated
        visible = [t for t in updated if t.missed == 0]
        tool = next((TOOLS[b.label] for b in hud if b.label in TOOLS), "Chưa rõ")
        prompt = "Nhặt (F)" if any(b.label == "HUD Nhặt" for b in hud) else ""
        target = choose_target(visible, tool, prompt)
        parts = [scene]
        if target != "Chưa thấy mục tiêu":
            parts.append(target)
        if tool != "Chưa rõ":
            parts.append(tool)
        if prompt:
            parts.append(prompt)
        return ContextSnapshot(
            scene=scene,
            tool=tool,
            prompt=prompt,
            target=target,
            summary=" · ".join(parts),
            tracks=(*visible, *hud),
            id_switches=self.switches,
        )
