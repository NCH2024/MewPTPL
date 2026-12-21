"""Phase 1 is read-only. At frame t, predict the control interval (t, t+1]."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from config.preferences import ALLOWED, MOVES
from safety.planet import normalized

LENGTH = 8
SIZE = 224
KEYS = (*MOVES, *sorted(ALLOWED), "tab")
COLUMNS = [*KEYS, *("tap:" + k for k in KEYS)]
N = len(COLUMNS)
SCALE = 120.0
MEAN = np.float32([0.485, 0.456, 0.406])
STD = np.float32([0.229, 0.224, 0.225])


def is_holdout(folder):
    """A local marker keeps a test session out of both training and validation."""
    folder = Path(folder).resolve()
    return (folder.parent / "holdout" / (folder.name + ".txt")).is_file()


def has_labels(folder):
    """Skip image-only sessions without touching them or opening every JPEG."""
    try:
        with (folder / "actions.jsonl").open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                if any(k in KEYS for k in row["keys"]) or any(
                    down and k in KEYS for _, k, down in row["events"]
                ):
                    return True
    except (OSError, ValueError, TypeError, KeyError):
        return False
    return False


def preprocess(image):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    rgb = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return ((np.asarray(rgb, dtype=np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def encode(held, taps, mouse):
    return np.float32(
        [
            *(k in held for k in KEYS),
            *(k in taps for k in KEYS),
            *np.clip(np.array(mouse) / SCALE, -1, 1),
        ]
    )


@dataclass
class Row:
    image: Path
    time: float
    fps: int
    action: np.ndarray
    map_open: bool = False


def read_session(folder):
    rows = []
    with (folder / "actions.jsonl").open(encoding="utf8") as f:
        for i, line in enumerate(f, 1):
            try:
                raw = json.loads(line)
                path = (folder / raw["image"]).resolve()
                if path.parent != folder.resolve() or not path.is_file():
                    raise ValueError("Không tìm thấy ảnh trong phiên")
                with Image.open(path) as im:
                    map_open = normalized(np.asarray(im.convert("RGB"))) is not None
                t, fps = float(raw["t_ms"]), int(raw["fps"])
                if (
                    not np.isfinite(t)
                    or t < 0
                    or (rows and rows[-1].time >= t)
                    or not 5 <= fps <= 10
                ):
                    raise ValueError("Thời gian/FPS sai")
                if (
                    not isinstance(raw["keys"], list)
                    or not all(isinstance(key, str) for key in raw["keys"])
                    or not isinstance(raw["events"], list)
                    or not isinstance(raw["mouse"], list)
                    or len(raw["mouse"]) != 2
                    or not np.isfinite(raw["mouse"]).all()
                ):
                    raise ValueError("Dữ liệu thao tác không hợp lệ")
                pressed = set()
                for stamp, key, down in raw["events"]:
                    if (
                        not isinstance(key, str)
                        or not isinstance(down, bool)
                        or not np.isfinite(stamp)
                    ):
                        raise ValueError("Sự kiện không hợp lệ")
                    if down:
                        pressed.add(key)
                vec = encode(set(raw["keys"]), pressed, raw["mouse"])
                if vec.shape != (N + 2,) or not np.isfinite(vec).all():
                    raise ValueError("Nhãn chuột sai")
                rows.append(Row(path, t, fps, vec, map_open))
            except (ValueError, TypeError, KeyError, OSError) as err:
                raise ValueError(f"{folder.name}, dòng {i}: {err}") from err
    if len(rows) < LENGTH + 1:
        raise ValueError(f"{folder.name}: cần thêm ảnh liên tiếp")
    return rows


class Sequences:
    def __init__(self, sessions):
        self.windows = []
        for rows in sessions:
            start = 0
            for i, r in enumerate(rows):
                # Neither inputs nor the prediction target may span an M screen.
                if r.map_open:
                    start = i + 1
                    continue
                if i and (
                    r.time - rows[i - 1].time > 2000 / r.fps or r.fps != rows[i - 1].fps
                ):
                    start = i
                if i - start >= LENGTH:
                    self.windows.append(rows[i - LENGTH : i + 1])
        if not self.windows:
            raise ValueError("Cần thêm dữ liệu liên tục để chia train và validation")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        seq = self.windows[i]
        images = []
        for r in seq[:-1]:
            with Image.open(r.image) as image:
                images.append(preprocess(image))
        return np.stack(images), np.stack([r.action for r in seq[:-1]]), seq[-1].action


def split(folders):
    folders = list(dict.fromkeys(folders))
    for folder in folders:
        if is_holdout(folder):
            raise ValueError(f"Phiên {Path(folder).name} được giữ riêng để kiểm thử.")
    sessions = [read_session(Path(f)) for f in folders]
    if not sessions:
        raise ValueError("Hãy ghi ít nhất một phiên bằng F9")
    if len(sessions) == 1:
        rows = sessions[0]
        cut = int(len(rows) * 0.8)
        return Sequences([rows[: cut - LENGTH]]), Sequences([rows[cut:]])
    cut = max(1, int(len(sessions) * 0.8))
    return Sequences(sessions[:cut]), Sequences(sessions[cut:])
