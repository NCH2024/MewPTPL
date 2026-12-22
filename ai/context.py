"""Causal features for offline policy experiments. Never send inputs to the game."""

from collections import deque

import numpy as np

from overlay.centers import CenterDetector
from overlay.detection import Detector
from overlay.tracking import Tracker, center

STEPS = 16
TOOLS = ("Rìu", "Tưới", "Cần câu", "Vợt", "Tay không")
WIDTH = 256 * 2 + 5 + len(TOOLS) + 1


def context(snapshot):
    world = [t for t in snapshot.tracks if t.track_id and not t.missed]
    agent = next((center(t.bounds) for t in world if t.label == "Nhân vật"), None)
    targets = [t.bounds for t in world if t.label != "Nhân vật"]
    position = (0,) * 5
    if agent and targets:

        def distance(rect):
            x, y = center(rect)
            return (x - agent[0]) ** 2 + (y - agent[1]) ** 2

        rect = min(targets, key=distance)
        x, y = center(rect)
        position = (1, x - agent[0], y - agent[1], rect[2] - rect[0], rect[3] - rect[1])
    pickup = max((t.score for t in snapshot.tracks if t.label == "HUD Nhặt"), default=0)
    return np.float32([*position, *(snapshot.tool == key for key in TOOLS), pickup])


class Observer:
    def __init__(self, folder, cuda=False):
        self.vision = CenterDetector(folder, cuda)
        self.hud = Detector(hud_only=True)
        self.tracker = Tracker()
        self.frames = deque(maxlen=STEPS)
        self.reset()

    def reset(self):
        self.tracker.reset()
        self.frames.clear()
        self.last = None

    def close(self):
        self.vision.close()
        self.hud.close()

    def observe(self, rgb, t_ms):
        if self.last is not None and not 0 < t_ms - self.last <= 200:
            self.reset()
        boxes, features = self.vision.observe(rgb)
        state = self.tracker.update((*boxes, *self.hud.detect(rgb)), rgb, t_ms / 1000)
        if state.scene != "Cảnh chơi":
            self.reset()
            return None
        diff = (
            features - self.frames[-1][:256] if self.frames else np.zeros_like(features)
        )
        self.frames.append(np.concatenate((features, diff, context(state))))
        self.last = t_ms
        return self.frames[-1]

    def window(self):
        if len(self.frames) == STEPS:
            return np.stack(self.frames)[None]
        return None
