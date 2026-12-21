import asyncio
import json
import time

import flet as ft

from ai.dataset import has_labels, is_holdout
from config.preferences import ALLOWED, DATA, MODELS
from config.settings import ROOT
from ui.components import button, card, choice, label, note, section


class Model:
    def __init__(self, app):
        self.app = app
        self.models = choice("Mô hình ONNX", [])
        self.models.on_change = self.summary
        self.info = note()
        self.pilot = False
        self.sessions = choice("Bộ dữ liệu", [])
        self.kind = choice(
            "Backbone",
            [("mobile", "MobileNetV3 · pretrained"), ("tiny", "CNN nhẹ · offline")],
            "mobile",
        )
        self.epochs = choice(
            "Epoch", [(str(n), str(n)) for n in (1, 3, 5, 10, 20, 40)], "5"
        )
        self.finetune = ft.Checkbox(label="Tinh chỉnh lớp cuối MobileNet")
        self.icons = ft.Checkbox(label="Học thêm biểu tượng")
        self.gpu = ft.Switch(label="Ưu tiên CUDA khi suy luận")
        self.train = button("Huấn luyện", self.toggle, ft.Icons.PLAY_ARROW)
        self.progress = note()
        p = app.prefs
        self.keys = ft.TextField(
            label="Phím tương tác",
            value=", ".join(p.interactions),
            multiline=True,
            min_lines=1,
            max_lines=3,
            border_radius=16,
        )
        self.camera = choice(
            "Camera",
            [("free", "Rê chuột"), ("right", "Giữ chuột phải"), ("off", "Không xoay")],
            p.camera,
        )
        self.gain = ft.Slider(
            min=0.1, max=3, divisions=29, value=p.gain, label="{value}×"
        )
        self.apply = button("Lưu điều khiển", self.save, primary=False)
        self.dark = ft.Switch(label="Giao diện tối", value=p.dark, on_change=app.theme)
        self.pin = ft.Switch(
            label="Luôn trên cùng",
            value=p.pin,
            on_change=app.theme,
            disabled=app.preview,
        )
        self.alternate = ft.Switch(
            label="Dùng F7 / F6 thay F9 / F8", value=p.alternate, on_change=app.theme
        )
        self.folders = {}
        self.skipped = note()
        self.paths = {}

    async def save(self, e):
        keys = list(
            dict.fromkeys(
                k.strip().lower() for k in self.keys.value.split(",") if k.strip()
            )
        )
        if not set(keys) <= ALLOWED:
            self.app.runtime.error = "Chỉ dùng các phím được hỗ trợ bên dưới."
        else:
            p = self.app.prefs
            p.camera = self.camera.value
            p.interactions = keys
            p.gain = self.gain.value
            await self.app.save()
        self.app.sync()

    def selected(self):
        return self.paths.get(self.models.value)

    async def summary(self, e=None):
        selected = self.selected()
        self.pilot = False
        if selected:
            try:
                raw = await asyncio.to_thread(
                    (selected / "metadata.json").read_text, encoding="utf8"
                )
                if self.selected() != selected:
                    return
                meta = json.loads(raw)
                self.pilot = bool(meta.get("pilot", False))
                best = min(meta["metrics"], key=lambda row: row["val"])
                if self.pilot:
                    lines = [
                        f"{meta['kind']} · Thử nghiệm · Chỉ Dry-Run",
                        f"F1 khi tự dự đoán liên tiếp · {meta['self_f1']:.3f}",
                        f"F1 khi biết thao tác trước · {best['f1']:.3f}",
                    ]
                    if "tap_f1" in meta:
                        lines.append(f"F1 bắt đầu nhấn mới · {meta['tap_f1']:.3f}")
                    if meta.get("require_pickup_hud"):
                        lines.append("Lọc ngữ cảnh · Yêu cầu HUD Nhặt cho phím F")
                    if (DATA / "overlay/regions/objects.onnx").is_file():
                        lines.append("Nhận diện vùng · ONNX vùng đã cài đặt")
                    self.info.value = "\n".join(lines)
                else:
                    self.info.value = f"{meta['kind']}  •  F1 {best['f1']:.2f}  •  Camera {best['mae']:.1f}px"
            except (OSError, ValueError, KeyError, TypeError):
                self.info.value = "Metadata không hợp lệ"
        else:
            self.info.value = (
                "Chưa có mô hình. Ghi một phiên bằng F9 rồi huấn luyện tại đây."
            )
        self.app.sync()

    async def scan(self, e=None, latest=False):
        def scan_files():
            def folders(root, name):
                return {
                    p.name: p
                    for p in sorted(root.glob("*"), reverse=True)
                    if (p / name).is_file()
                }

            if self.app.preview:
                return {}, {}, 0, 0
            sessions = folders(ROOT, "actions.jsonl")
            available = {k: v for k, v in sessions.items() if not is_holdout(v)}
            valid = {k: v for k, v in available.items() if has_labels(v)}
            return (
                valid,
                folders(MODELS, "metadata.json"),
                len(available) - len(valid),
                len(sessions) - len(available),
            )

        self.folders, self.paths, skipped, reserved = await asyncio.to_thread(
            scan_files
        )
        self.skipped.visible = bool(skipped or reserved)
        self.skipped.value = " ".join(
            filter(
                None,
                [
                    f"Giữ riêng {reserved} phiên kiểm thử." if reserved else "",
                    f"Bỏ qua {skipped} phiên thiếu nhãn hoặc lỗi log. Ảnh vẫn có thể dùng để quét bản đồ M."
                    if skipped
                    else "",
                ],
            )
        )
        self.sessions.options = [
            ft.dropdown.Option("*", "Tất cả phiên có thao tác")
        ] + [ft.dropdown.Option(k) for k in self.folders]
        if self.sessions.value not in self.folders and self.sessions.value != "*":
            self.sessions.value = "*" if self.folders else None
        self.models.options = [ft.dropdown.Option(k) for k in self.paths]
        if latest or self.models.value not in self.paths:
            self.models.value = next(iter(self.paths), None)
        await self.app.home.scan_sessions()
        await self.summary()

    async def toggle(self, e):
        rt = self.app.runtime
        if rt.training:
            rt.command("stop")
        elif self.folders:
            folders = (
                list(self.folders.values())
                if self.sessions.value == "*"
                else [self.folders[self.sessions.value]]
            )
            rt.train(
                folders,
                self.kind.value,
                int(self.epochs.value),
                self.icons.value,
                self.finetune.value,
            )
        self.app.sync()

    def sync(self):
        rt = self.app.runtime
        training = rt.training
        self.progress.value = rt.progress or (
            "Ghi ít nhất 45 ảnh liên tục có thao tác để tách train và validation."
            if not self.folders
            else "Chỉ dùng dữ liệu thật đã ghi."
        )
        if training:
            self.progress.value += f"   ·   {int(time.monotonic() - rt.started)}s"
        self.train.text = "Hủy huấn luyện" if training else "Huấn luyện"
        self.train.disabled = self.app.preview or (
            not training and (rt.busy or not self.folders)
        )
        self.sessions.disabled = rt.busy or not self.folders
        self.models.disabled = rt.busy or not self.paths
        for item in (
            self.kind,
            self.epochs,
            self.finetune,
            self.icons,
            self.gpu,
            self.alternate,
            self.apply,
        ):
            item.disabled = rt.busy

    def controls(self):
        return [
            card(
                section("Suy luận", ft.Icons.MEMORY, ft.Colors.PRIMARY),
                self.info,
                self.models,
                self.gpu,
            ),
            card(
                label("Huấn luyện"),
                self.sessions,
                self.skipped,
                self.kind,
                self.progress,
                self.train,
                self.epochs,
                self.finetune,
                self.icons,
                note(
                    "CNN offline học từ đầu. Ảnh biểu tượng cần thư mục background và ít nhất một nhãn khác."
                ),
            ),
            card(
                label("Điều khiển"),
                self.keys,
                note(", ".join(sorted(ALLOWED)) + " · Tab đổi công cụ"),
                self.camera,
                note("Độ nhạy camera"),
                self.gain,
                self.apply,
            ),
            card(
                label("Giao diện và phím tắt"),
                self.dark,
                self.pin,
                self.alternate,
                note("F9 ghi / dừng   •   F8 tạm nghỉ\nF10 dừng khẩn cấp"),
            ),
        ]
