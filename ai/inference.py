"""ONNX only. Keep PyTorch out of desktop capture and playback."""

import json
from collections import deque
from dataclasses import dataclass

import numpy as np

from ai.dataset import COLUMNS, KEYS, LENGTH, SCALE, SIZE, N, encode, preprocess
from safety.localization import crop


@dataclass(frozen=True)
class Action:
    held: frozenset = frozenset()
    taps: frozenset = frozenset()
    mouse: tuple = (0, 0)

    def vector(self):
        return encode(self.held, self.taps, self.mouse)

    def describe(self):
        text = " + ".join(sorted(self.held | self.taps)).upper()
        if any(self.mouse):
            text += f"  dx/dy {self.mouse}"
        return text.strip() or "Đứng yên"


def session(path, cuda=False):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 2
    providers = ["CPUExecutionProvider"]
    if cuda and "CUDAExecutionProvider" in ort.get_available_providers():
        ort.preload_dlls()
        opts.intra_op_num_threads = 1
        # Keep FP32 decision thresholds consistent with the CPU environment.
        providers.insert(0, ("CUDAExecutionProvider", {"use_tf32": "0"}))
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers)


class Inference:
    def __init__(self, folder, cuda=False):
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf8"))
        if (
            meta.get("version") != 1
            or meta.get("columns") != COLUMNS
            or meta.get("length") != LENGTH
            or meta.get("size") != SIZE
            or meta.get("scale") != SCALE
        ):
            raise ValueError("Model không tương thích")
        self.pilot = bool(meta.get("pilot", False))
        self.require_pickup_hud = bool(meta.get("require_pickup_hud", False))
        self.thresholds = np.full(N, 0.65, dtype=np.float32)
        if "thresholds" in meta:
            custom = np.asarray(meta["thresholds"], dtype=np.float32)
            if custom.shape != (N,) or not np.isfinite(custom).all():
                raise ValueError("Ngưỡng model không hợp lệ")
            self.thresholds = custom
        self.enabled = np.asarray(meta["enabled"], dtype=bool)
        if self.enabled.shape != (N,):
            raise ValueError("Số nhãn sai")
        self.mouse_axes = np.asarray(meta["mouse_axes"], dtype=bool)
        if self.mouse_axes.shape != (2,):
            raise ValueError("Nhãn camera sai")
        self.fps = int(meta["fps"])
        if not 5 <= self.fps <= 10:
            raise ValueError("FPS model sai")
        self.net = session(folder / "model.onnx", cuda)
        self.provider = self.net.get_providers()[0]
        self.frames = deque(maxlen=LENGTH)
        self.history = deque(maxlen=LENGTH)
        self.labels = meta.get("icons", [])
        self.icons = session(folder / "icons.onnx", cuda) if self.labels else None
        self.icon = ""
        self.candidates = ()

    @staticmethod
    def label_name(column: str) -> str:
        tap = column.startswith("tap:")
        key = column[4:] if tap else column
        pretty = {
            "mouse_left": "Chuột trái",
            "mouse_right": "Chuột phải",
            "tab": "Tab",
            "shift": "Shift",
            "space": "Space",
        }.get(key, key.upper())
        return f"Nhấn {pretty}" if tap else f"Giữ {pretty}"

    def predict(self, rgb, previous, roi=()):
        self.frames.append(preprocess(rgb))
        self.history.append(previous.vector())
        if self.icons and roi:
            logits = self.icons.run(None, {"images": preprocess(crop(rgb, roi))[None]})[
                0
            ][0]
            p = np.exp(logits - logits.max())
            self.icon = f"{self.labels[int(p.argmax())]} {p.max() / p.sum():.0%}"
        if len(self.frames) < LENGTH:
            self.candidates = ()
            return Action()
        logits, mouse = self.net.run(
            None,
            {
                "frames": np.stack(self.frames)[None],
                "history": np.stack(self.history)[None],
            },
        )
        if (
            logits.shape != (1, N)
            or mouse.shape != (1, 2)
            or not all(np.isfinite(v).all() for v in (logits, mouse))
        ):
            raise ValueError("Đầu ra ONNX không hợp lệ")
        p = 1 / (1 + np.exp(-np.clip(logits[0], -30, 30)))
        active_scores = np.where(self.enabled, p, -1.0)
        top_ids = np.argsort(-active_scores)[:3]
        self.candidates = tuple(
            (self.label_name(COLUMNS[int(i)]), float(p[int(i)]))
            for i in top_ids
            if active_scores[int(i)] >= 0
        )
        held, taps = np.split((p >= self.thresholds) & self.enabled, 2)
        dx, dy = np.rint(np.clip(mouse[0], -1, 1) * SCALE * self.mouse_axes).astype(int)
        return Action(
            frozenset(k for k, v in zip(KEYS, held) if v),
            frozenset(k for k, v in zip(KEYS, taps) if v),
            (int(dx), int(dy)),
        )

    def refine(
        self,
        action: Action,
        boxes=(),
        scene: str = "Cảnh chơi",
        has_detector: bool = True,
    ):
        """Gate context-dependent predictions without mutating raw ONNX outputs."""
        if scene != "Cảnh chơi":
            return Action(), f"Chặn dự đoán ({scene})"
        if (
            self.require_pickup_hud
            and has_detector
            and "f" in action.taps
            and not any(b.label == "HUD Nhặt" for b in boxes)
        ):
            return (
                Action(action.held, action.taps - {"f"}, action.mouse),
                "Lọc nhấn F (chưa thấy HUD Nhặt)",
            )
        return action, ""
