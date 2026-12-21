"""Optional supervised recognition on user-labelled crops only."""

from PIL import Image
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from ai.dataset import preprocess
from ai.model import encoder


class Crops:
    def __init__(self, root):
        self.labels = []
        self.samples = []
        for folder in sorted(root.iterdir()):
            if not folder.is_dir():
                continue
            files = [
                p
                for p in folder.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
            ]
            if files:
                self.samples.extend((p, len(self.labels)) for p in files)
                self.labels.append(folder.name)
        if "background" not in self.labels or len(self.labels) < 2:
            raise ValueError("Cần ảnh background và ít nhất một lớp biểu tượng")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return preprocess(image), label


def train_icons(root, kind, epochs, check, export):
    crops = Crops(root)
    backbone, width = encoder(kind)
    if kind == "mobile":
        backbone.eval()
    net = nn.Sequential(backbone, nn.Linear(width, len(crops.labels)))
    opt = AdamW(net.parameters(), lr=0.001)
    for _ in range(epochs):
        for x, y in DataLoader(crops, batch_size=8, shuffle=True):
            check()
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(x), y)
            loss.backward()
            opt.step()
    export(net, (x[:1],), ["images"], ["class_logits"], "icons.onnx")
    return crops.labels
