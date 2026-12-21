"""Pure rendering and placement shared by desktop and replay tests."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from overlay.tracking import box_color


@dataclass(frozen=True)
class Frame:
    timestamp: float
    prediction: str
    safety: str
    reason: str
    boxes: tuple
    fps: float
    ms: float
    ready: bool
    tracks: tuple = ()
    context: str = ""


def rectangles(boxes, size):
    w, h = size
    return [
        tuple(round(v * dim) for v, dim in zip(item.bounds, (w, h, w, h)))
        for item in boxes
    ]


def intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class Placement:
    def __init__(self):
        self.current = None
        self.since = 0.0

    def choose(self, size, mouse, boxes, now):
        w, h = size
        width, height = dimensions(size)
        if w < width + 24 or h < height + 24:
            return None
        x, y = mouse
        candidates = []
        for l, t in (
            (16, h - height - 62),
            (w - width - 16, h - height - 62),
            (16, 68),
            (w - width - 16, 68),
        ):
            t = max(12, min(t, h - height - 12))
            rect = (l, t, l + width, t + height)
            if intersects(rect, (x - 80, y - 80, x + 80, y + 80)):
                continue
            score = sum(intersects(rect, b) for b in rectangles(boxes, size))
            candidates.append((score, (l, t)))
        if not candidates:
            return None
        best = min(candidates, key=lambda c: c[0])
        for score, pos in candidates:
            if pos == self.current and (score <= best[0] or now - self.since < 0.5):
                return pos
        self.current = best[1]
        self.since = now
        return self.current


def dimensions(size):
    scale = min(1.3, max(1.0, size[0] / 1600))
    return round(260 * scale), round(92 * scale)


@lru_cache(maxsize=24)
def font(size, bold=False):
    for path in (
        Path("C:/Windows/Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf"),
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def fit(text, face, width):
    if face.getlength(text) <= width:
        return text
    while text and face.getlength(text + "…") > width:
        text = text[:-1]
    return text + "…"


def prediction_line(action, boxes):
    names = {"mouse_left": "Chuột trái", "mouse_right": "Chuột phải"}
    if any(b.label == "HUD Nhặt" for b in boxes):
        names["f"] = "F (Nhặt)"
    keys = [names.get(k, k.upper()) for k in sorted(action.held | action.taps)]
    if not keys and any(action.mouse):
        return f"Rê chuột {action.mouse}"
    return " + ".join(keys) or "Đứng yên"


def draw(frame, size, popup):
    # Pure black is the transparent color key. Labels have solid backgrounds.
    image = Image.new("RGB", size)
    pen = ImageDraw.Draw(image)
    w, h = size
    pw, ph = dimensions(size)
    s = ph / 92
    small = font(round(12 * s), True)
    # Draw all outlines first so a later overlapping box cannot cross a label.
    items = frame.tracks or frame.boxes
    outlines = []
    for obj, rect in zip(items, rectangles(items, size)):
        color = box_color(obj.label)
        pen.rectangle(rect, outline=color, width=2)
        outlines.append((obj, rect, color))
    tags = []
    for obj, (x, y, u, v), color in outlines:
        name = getattr(obj, "tag", obj.label)
        label = fit(f"{name}  {obj.score:.2f}", small, min(205, w - 10))
        tw = round(small.getlength(label)) + 12
        th = round(22 * s)
        l = max(0, min(x, w - tw))
        for t in (y - th, v, y):
            tag = (l, t, l + tw, t + th)
            if t >= 0 and t + th <= h and not any(intersects(tag, r) for r in tags):
                pen.rounded_rectangle(tag, 5, fill=color)
                pen.text(
                    (l + 6, t + th // 2), label, fill="#102521", font=small, anchor="lm"
                )
                tags.append(tag)
                break
    if popup is not None:
        left, top = popup

        def line(y, text, face, color):
            pen.text(
                (left + round(13 * s), top + round(y * s)),
                fit(text, face, pw - round(26 * s)),
                fill=color,
                font=face,
                anchor="lm",
            )

        pen.rounded_rectangle(
            (left, top, left + pw, top + ph),
            round(16 * s),
            fill="#121A25",
            outline="#526479",
            width=1,
        )
        line(
            16,
            f"MEW   /   DRY-RUN     {frame.fps:.1f} fps   ·   {frame.ms:.0f} ms",
            small,
            "#64EACB",
        )
        line(
            40,
            ("Dự đoán  " + frame.prediction)
            if frame.ready
            else "Đang lấy 8 khung hình…",
            font(round(16 * s), True),
            "#F8FAFF",
        )
        info = frame.reason or frame.safety
        if frame.context:
            info = f"{frame.context}   ·   {info}"
        line(
            62,
            info,
            font(round(12 * s)),
            "#F4C881" if frame.safety != "SAFE" else "#89E5CC",
        )
        line(
            79,
            f"{len(items)} khung   ·   0 lệnh gửi   ·   F10 dừng",
            font(round(12 * s)),
            "#B4C4D8",
        )
    return image
