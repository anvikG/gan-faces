#!/usr/bin/env python3
"""Generate faces from the trained energy-based GAN generator.

  python sample.py --n 16 --seed 0 --out samples.png
"""
import argparse

import torch
from torch import nn
from torchvision.utils import save_image


class Generator(nn.Module):
    """DCGAN-style generator: 128-d noise to a 3x64x64 image in [-1, 1]."""

    def __init__(self, z_dim=128):
        super().__init__()
        widths = [z_dim, 256, 128, 64, 32]
        layers = []
        for i, (c_in, c_out) in enumerate(zip(widths, widths[1:])):
            stride, pad = (1, 0) if i == 0 else (2, 1)
            layers += [
                nn.ConvTranspose2d(c_in, c_out, 4, stride, pad, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(True),
            ]
        layers += [nn.ConvTranspose2d(widths[-1], 3, 4, 2, 1, bias=False), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z.view(z.size(0), -1, 1, 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/G_ema_final_pairwise.pth")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="samples.png")
    a = p.parse_args()

    g = Generator()
    g.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    g.eval()
    torch.manual_seed(a.seed)
    with torch.no_grad():
        img = g(torch.randn(a.n, 128))
    save_image(img, a.out, nrow=int(a.n**0.5), normalize=True, value_range=(-1, 1))
    print(f"wrote {a.out}: {tuple(img.shape)}")


if __name__ == "__main__":
    main()
