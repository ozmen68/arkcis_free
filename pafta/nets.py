"""Hazır eğitilmiş ağırlıkların yüklendiği ağ yapıları (ResNet kodlayıcılı U-Net ve RetinaNet)."""
import math

import numpy as np

from .core import PaftaError


def torch_():
    try:
        import torch
    except Exception as exc:
        raise PaftaError(f"Bu işlem için PyTorch gerekir ve bu kurulumda açılamadı: {exc}") from exc
    return torch


def _resnet(torch, deep):
    """ResNet-34 (deep=False) ya da ResNet-50 gövdesi; katman adları yaygın ağırlık dosyalarıyla aynıdır."""
    nn, F = torch.nn, torch.nn.functional
    grow = 4 if deep else 1

    class Unit(nn.Module):
        def __init__(self, a, c, step):
            super().__init__()
            if deep:
                self.conv1, self.bn1 = nn.Conv2d(a, c, 1, bias=False), nn.BatchNorm2d(c)
                self.conv2, self.bn2 = nn.Conv2d(c, c, 3, step, 1, bias=False), nn.BatchNorm2d(c)
                self.conv3, self.bn3 = nn.Conv2d(c, c * 4, 1, bias=False), nn.BatchNorm2d(c * 4)
            else:
                self.conv1, self.bn1 = nn.Conv2d(a, c, 3, step, 1, bias=False), nn.BatchNorm2d(c)
                self.conv2, self.bn2 = nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
            self.downsample = nn.Sequential(nn.Conv2d(a, c * grow, 1, step, bias=False), nn.BatchNorm2d(c * grow)) if step > 1 or a != c * grow else None

        def forward(self, x):
            y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
            if deep:
                y = self.bn3(self.conv3(F.relu(y)))
            return F.relu(y + (x if self.downsample is None else self.downsample(x)))

    class Body(nn.Module):
        def __init__(self, bands=3):
            super().__init__()
            self.conv1, self.bn1 = nn.Conv2d(bands, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64)
            a = 64
            for i, (c, n) in enumerate(zip((64, 128, 256, 512), (3, 4, 6, 3)), 1):
                row = []
                for k in range(n):
                    row.append(Unit(a, c, 2 if k == 0 and i > 1 else 1))
                    a = c * grow
                setattr(self, f"layer{i}", nn.Sequential(*row))

        def forward(self, x):
            one = F.relu(self.bn1(self.conv1(x)))
            out, x = [one], F.max_pool2d(one, 3, 2, 1)
            for i in range(1, 5):
                x = getattr(self, f"layer{i}")(x)
                out.append(x)
            return out
    return Body


def unet34(outputs, mean, std, objects=False, bands=3):
    """ResNet-34 kodlayıcılı U-Net. objects: çözücü yarım çözünürlükte durur (nesne ağı)."""
    torch = torch_()
    nn, F = torch.nn, torch.nn.functional

    def pair(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))

    class Up(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.conv1, self.conv2 = pair(a, b), pair(b, b)

        def forward(self, x, skip=None):
            x = F.interpolate(x, scale_factor=2.0, mode="nearest")
            return self.conv2(self.conv1(x if skip is None else torch.cat([x, skip], 1)))

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            sizes = [(768, 256), (384, 128), (192, 64), (128, 32), (32, 16)]
            self.blocks = nn.ModuleList([Up(a, b) for a, b in sizes[:4 if objects else 5]])

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32)[None, :, None, None])
            self.register_buffer("std", torch.tensor(std, dtype=torch.float32)[None, :, None, None])
            self.encoder, self.decoder = _resnet(torch, False)(bands), Decoder()
            c = 32 if objects else 16
            self.segmentation_head = nn.Sequential(nn.Conv2d(c, outputs, 3, padding=1))
            if objects:
                nn.init.constant_(self.segmentation_head[0].bias[:outputs - 5], -3.5)

        def forward(self, x, raw=False):
            f = self.encoder((x - self.mean) / self.std)
            x = f[4]
            for i, block in enumerate(self.decoder.blocks):
                x = block(x, f[3 - i] if i < 4 else None)
            x = self.segmentation_head(x)
            if raw:
                return x
            return torch.cat([torch.sigmoid(x[:, :-4]), x[:, -4:]], 1) if objects else torch.softmax(x, 1)
    return Net()


def retinanet(classes, tile, zoom=2.0):
    """ResNet-50 + FPN RetinaNet; tile x tile görüntüden (n, 4) kutu ve (n, sınıf) güven verir."""
    torch = torch_()
    nn, F = torch.nn, torch.nn.functional
    size = int(tile * zoom)

    class Fpn(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner_blocks = nn.ModuleList([nn.ModuleList([nn.Conv2d(c, 256, 1)]) for c in (512, 1024, 2048)])
            self.layer_blocks = nn.ModuleList([nn.ModuleList([nn.Conv2d(256, 256, 3, padding=1)]) for _ in range(3)])
            self.extra_blocks = nn.ModuleDict({"p6": nn.Conv2d(256, 256, 3, 2, 1), "p7": nn.Conv2d(256, 256, 3, 2, 1)})

        def forward(self, xs):
            last, out = self.inner_blocks[2][0](xs[2]), []
            out.append(self.layer_blocks[2][0](last))
            for i in (1, 0):
                side = self.inner_blocks[i][0](xs[i])
                last = side + F.interpolate(last, size=(side.shape[-2], side.shape[-1]), mode="nearest")
                out.insert(0, self.layer_blocks[i][0](last))
            p6 = self.extra_blocks["p6"](out[-1])
            return [*out, p6, self.extra_blocks["p7"](F.relu(p6))]

    class Head(nn.Module):
        def __init__(self, name, n):
            super().__init__()
            self.conv = nn.ModuleList([nn.ModuleList([nn.Conv2d(256, 256, 3, padding=1)]) for _ in range(4)])
            setattr(self, name, nn.Conv2d(256, 9 * n, 3, padding=1))
            self.name, self.n = name, n

        def forward(self, xs):
            out = []
            for x in xs:
                for c in self.conv:
                    x = F.relu(c[0](x))
                x = getattr(self, self.name)(x)
                h, w = x.shape[-2], x.shape[-1]
                out.append(x.view(1, 9, self.n, h, w).permute(0, 3, 4, 1, 2).reshape(-1, self.n))
            return torch.cat(out)

    def anchors():
        rows, n = [], size
        sizes = [math.ceil(size / 8)]
        for _ in range(4):
            sizes.append(math.ceil(sizes[-1] / 2))
        for base, cells in zip((32, 64, 128, 256, 512), sizes):
            step = n // cells
            scale = np.array([base, int(base * 2**(1 / 3)), int(base * 2**(2 / 3))], float)
            ratio = np.sqrt([.5, 1, 2])
            w, h = (1 / ratio[:, None] * scale).ravel(), (ratio[:, None] * scale).ravel()
            cell = np.round(np.stack([-w, -h, w, h], 1) / 2)
            y, x = np.meshgrid(np.arange(cells) * step, np.arange(cells) * step, indexing="ij")
            shift = np.stack([x, y, x, y], -1).reshape(-1, 1, 4)
            rows.append((shift + cell).reshape(-1, 4))
        return np.concatenate(rows)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.ModuleDict({"body": _resnet(torch, True)(), "fpn": Fpn()})
            self.head = nn.ModuleDict({"classification_head": Head("cls_logits", classes), "regression_head": Head("bbox_reg", 4)})
            a = torch.tensor(anchors(), dtype=torch.float32)
            self.register_buffer("mid", (a[:, :2] + a[:, 2:]) / 2)
            self.register_buffer("wh", a[:, 2:] - a[:, :2])
            self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
            self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

        def forward(self, x):
            x = (x / 255 - self.mean) / self.std
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
            f = self.backbone["fpn"](self.backbone["body"](x)[2:])
            score = torch.sigmoid(self.head["classification_head"](f))
            d = self.head["regression_head"](f)
            mid, half = self.mid + d[:, :2] * self.wh, torch.exp(d[:, 2:].clamp(max=math.log(1000 / 16))) * self.wh / 2
            return torch.cat([mid - half, mid + half], 1) / zoom, score
    return Net()
