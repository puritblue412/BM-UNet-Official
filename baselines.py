"""Convolutional baselines sharing the same interface as BM-UNet."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=64):
        super().__init__()
        self.d1 = DoubleConv(in_ch, base)
        self.d2 = DoubleConv(base, base * 2)
        self.d3 = DoubleConv(base * 2, base * 4)
        self.d4 = DoubleConv(base * 4, base * 8)
        self.bottleneck = DoubleConv(base * 8, base * 16)
        self.u4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.c4 = DoubleConv(base * 16, base * 8)
        self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.c3 = DoubleConv(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.c2 = DoubleConv(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.c1 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, out_ch, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        d1 = self.d1(x)
        d2 = self.d2(self.pool(d1))
        d3 = self.d3(self.pool(d2))
        d4 = self.d4(self.pool(d3))
        b = self.bottleneck(self.pool(d4))
        x = self.c4(torch.cat([self.u4(b), d4], 1))
        x = self.c3(torch.cat([self.u3(x), d3], 1))
        x = self.c2(torch.cat([self.u2(x), d2], 1))
        x = self.c1(torch.cat([self.u1(x), d1], 1))
        return torch.sigmoid(self.out(x))


class AttentionGate(nn.Module):
    def __init__(self, g_ch, x_ch, mid_ch):
        super().__init__()
        self.wg = nn.Conv2d(g_ch, mid_ch, 1)
        self.wx = nn.Conv2d(x_ch, mid_ch, 1)
        self.psi = nn.Conv2d(mid_ch, 1, 1)

    def forward(self, g, x):
        g = F.interpolate(self.wg(g), size=x.shape[-2:], mode="bilinear", align_corners=False)
        a = torch.sigmoid(self.psi(F.relu(g + self.wx(x))))
        return x * a


class AttentionUNet(UNet):
    def __init__(self, in_ch=1, out_ch=1, base=64):
        super().__init__(in_ch, out_ch, base)
        self.ag4 = AttentionGate(base * 16, base * 8, base * 4)
        self.ag3 = AttentionGate(base * 8, base * 4, base * 2)
        self.ag2 = AttentionGate(base * 4, base * 2, base)
        self.ag1 = AttentionGate(base * 2, base, base // 2)

    def forward(self, x):
        d1 = self.d1(x)
        d2 = self.d2(self.pool(d1))
        d3 = self.d3(self.pool(d2))
        d4 = self.d4(self.pool(d3))
        b = self.bottleneck(self.pool(d4))
        x = self.c4(torch.cat([self.u4(b), self.ag4(b, d4)], 1))
        x = self.c3(torch.cat([self.u3(x), self.ag3(x, d3)], 1))
        x = self.c2(torch.cat([self.u2(x), self.ag2(x, d2)], 1))
        x = self.c1(torch.cat([self.u1(x), self.ag1(x, d1)], 1))
        return torch.sigmoid(self.out(x))
