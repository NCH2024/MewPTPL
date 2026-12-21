import torch
from torch import nn

from ai.dataset import N


def encoder(kind):
    if kind == "mobile":
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        try:
            net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        except (OSError, RuntimeError) as err:
            raise RuntimeError(
                "Không tải được MobileNet. Kiểm tra mạng hoặc chọn CNN offline."
            ) from err
        return nn.Sequential(net.features, net.avgpool, nn.Flatten()).requires_grad_(
            False
        ), 576
    if kind != "tiny":
        raise ValueError("Backbone không hợp lệ")
    return nn.Sequential(
        nn.Conv2d(3, 16, 5, stride=4, padding=2),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 48, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((2, 2)),
        nn.Flatten(),
    ), 192


class Policy(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.encoder, width = encoder(kind)
        self.gru = nn.GRU(width + N + 2, 128, batch_first=True)
        self.buttons = nn.Linear(128, N)
        self.camera = nn.Sequential(nn.Linear(128, 2), nn.Tanh())

    def forward(self, frames, history):
        batch, length = frames.shape[:2]
        features = self.encoder(frames.flatten(0, 1)).reshape(batch, length, -1)
        states, _ = self.gru(torch.cat((features, history), dim=-1))
        last = states[:, -1]
        return self.buttons(last), self.camera(last)
