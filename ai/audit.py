"""Read-only audit of recorded sessions. Outputs stay under the ignored datasets root."""

import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from ai.dataset import is_holdout
from config.settings import ROOT
from safety.planet import normalized


def audit(folder: Path):
    result = Counter(
        dict.fromkeys(
            (
                "rows",
                "errors",
                "duplicates",
                "gaps",
                "map_frames",
                "input_frames",
                "quiet_frames",
                "mouse_moves",
            ),
            0,
        )
    )
    keys, down, up = Counter(), Counter(), Counter()
    issues = []
    seen = set()
    previous = None
    captures = []
    event_lags = []
    nearest = []
    prev_grab = None
    with (folder / "actions.jsonl").open(encoding="utf-8") as log:
        for line_no, line in enumerate(log, 1):
            result["rows"] += 1
            try:
                row = json.loads(line)
                fps = int(row["fps"])
                stamp = float(row["t_ms"])
                if not 5 <= fps <= 10 or not np.isfinite(stamp) or stamp < 0:
                    raise ValueError("Sai thời gian hoặc FPS")
                if previous is not None and (
                    stamp <= previous or stamp - previous > 2000 / fps
                ):
                    result["gaps"] += 1
                    issues.append([line_no, "Gián đoạn thời gian"])
                previous = stamp
                held, events, mouse = row["keys"], row["events"], row["mouse"]
                grab = row.get("t_grab_ms")
                if grab is not None:
                    start = row.get("t_grab_start_ms", stamp)
                    if not stamp <= start <= grab or not np.isfinite(grab):
                        raise ValueError("Mốc chụp không hợp lệ")
                    captures.append(grab - start)
                if not (
                    isinstance(held, list)
                    and all(isinstance(k, str) for k in held)
                    and isinstance(events, list)
                    and isinstance(mouse, list)
                    and len(mouse) == 2
                    and np.isfinite(mouse).all()
                ):
                    raise ValueError("Nhãn không hợp lệ")
                for t, k, pressed in events:
                    if not (
                        isinstance(k, str)
                        and isinstance(pressed, bool)
                        and np.isfinite(t)
                    ):
                        raise ValueError("Sự kiện không hợp lệ")
                    if grab is not None:
                        event_lags.append(abs(grab - t))
                        nearest.append(
                            min(abs(grab - t), abs(prev_grab - t))
                            if prev_grab is not None and grab - prev_grab <= 2000 / fps
                            else abs(grab - t)
                        )
                prev_grab = grab
                path = (folder / row["image"]).resolve()
                if path.parent != folder.resolve():
                    raise ValueError("Ảnh ngoài phiên")
                data = path.read_bytes()
                with Image.open(io.BytesIO(data)) as image:
                    frame = np.asarray(image.convert("RGB"))
                digest = hashlib.sha256(data).digest()
                if digest in seen:
                    result["duplicates"] += 1
                seen.add(digest)
                if normalized(frame) is not None:
                    result["map_frames"] += 1
                    continue
                keys.update(held)
                for _, k, pressed in events:
                    (down if pressed else up)[k] += 1
                result["mouse_moves"] += int(any(mouse))
                result[
                    "input_frames" if held or events or any(mouse) else "quiet_frames"
                ] += 1
            except (ValueError, TypeError, KeyError, OSError, OverflowError) as exc:
                result["errors"] += 1
                issues.append([line_no, str(exc)])

    def p95(values):
        return round(float(np.percentile(values, 95)), 3) if values else None

    return {
        **result,
        "held": keys,
        "press": down,
        "release": up,
        "issues": issues,
        "grab_p95_ms": p95(captures),
        "event_to_row_grab_p95_ms": p95(event_lags),
        "event_to_nearest_grab_p95_ms": p95(nearest),
    }


def main():
    sessions = {
        path.parent.name: audit(path.parent)
        for path in sorted(ROOT.glob("*/actions.jsonl"))
        if not is_holdout(path.parent)
    }
    if not sessions:
        raise SystemExit("Không có phiên ghi.")
    (ROOT / "audit.json").write_text(
        json.dumps(sessions, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Kiểm tra phiên ghi",
        "",
        "Ảnh M được đếm riêng. Cột có tín hiệu gồm phím, nút chuột, sự kiện và dịch chuyển chuột. Ảnh không có tín hiệu chưa được xác nhận là đứng yên. Trùng tính theo nội dung tệp trong từng phiên. Các cột trùng và gián đoạn có thể trùng với các nhóm khác.",
        "",
        "| Phiên | Dòng | Lỗi ảnh hoặc nhãn | Trùng | Gián đoạn | Ảnh M | Có tín hiệu | Không tín hiệu | Rê chuột |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in sessions.items():
        lines.append(
            f"| {name} | {s['rows']} | {s['errors']} | {s['duplicates']} | {s['gaps']} | {s['map_frames']} | {s['input_frames']} | {s['quiet_frames']} | {s['mouse_moves']} |"
        )
    for name, s in sessions.items():
        lines.extend(["", f"## {name}", ""])
        for field, title in [
            ("grab_p95_ms", "P95 thời gian chụp"),
            ("event_to_row_grab_p95_ms", "P95 sự kiện đến ảnh cùng dòng"),
            ("event_to_nearest_grab_p95_ms", "P95 sự kiện đến ảnh gần nhất"),
        ]:
            if s[field] is not None:
                lines.append(f"- {title} — {s[field]} ms")
        for field, title in [
            ("held", "Số ảnh giữ phím hoặc nút"),
            ("press", "Số lần nhấn"),
            ("release", "Số lần nhả"),
        ]:
            items = ", ".join(f"{k} × {n}" for k, n in sorted(s[field].items())) or "0"
            lines.append(f"- {title} — {items}")
    (ROOT / "audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(sessions)} sessions -> {ROOT / 'audit.md'}")


if __name__ == "__main__":
    main()
