import segmentation_models_pytorch as smp

import torch
from torch import nn


class DSConv(nn.Module):
    """Depthwise 3x3 + pointwise 1x1, each followed by BatchNorm + ReLU."""
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False),
            nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


def stage(cin, cout):
    return nn.Sequential(DSConv(cin, cout), DSConv(cout, cout))


class TinyUNet(nn.Module):
    def __init__(self, in_channels, classes=4, widths=(16, 32, 64, 128)):
        super().__init__()
        w = list(widths)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, w[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(w[0]), nn.ReLU(inplace=True))
        self.enc = nn.ModuleList([stage(w[0], w[0])] +
                                 [stage(w[i - 1], w[i]) for i in range(1, len(w))])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec = nn.ModuleList([stage(w[i] + w[i - 1], w[i - 1])
                                  for i in range(len(w) - 1, 0, -1)])
        self.head = nn.Conv2d(w[0], classes, 1)

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for i, enc in enumerate(self.enc):
            if i > 0:
                x = self.pool(x)          # 512 -> 256 -> 128 -> 64
            x = enc(x)
            skips.append(x)
        x = skips.pop()                   # deepest features, 128 ch at 64x64
        for dec in self.dec:
            x = self.up(x)
            x = dec(torch.cat([x, skips.pop()], dim=1))
        return self.head(x)
    
def build(cfg):
    if cfg["arch"] == "unet":
        return smp.Unet(
            encoder_name=cfg["encoder"],
            encoder_weights=cfg.get("encoder_weights", "imagenet"),
            in_channels=cfg["in_channels"],
            classes=4,
        )
    if cfg["arch"] == "tiny_unet":
        return TinyUNet(cfg["in_channels"], classes=4, widths=tuple(cfg.get("widths", [16,32,64,128])))
    raise ValueError(f"unknown arch {cfg['arch']}")


def count_params(model):
    return sum(p.numel() for p in model.parameters())