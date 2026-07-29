"""
Attention U-Net Architecture Implemented from Scratch in PyTorch.
Ref: Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas"
Incorporates Additive Attention Gates to highlight salient road features and suppress background clutter.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from unet import DoubleConv


class AttentionGate(nn.Module):
    """Additive Attention Gate filtering skip connection features (x) guided by gating signal (g)."""

    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        net = self.relu(g1 + x1)
        alpha = self.psi(net)
        return x * alpha


class AttentionUNet(nn.Module):
    """Attention U-Net for Road Extraction."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_features: int = 32):
        super().__init__()
        f = base_features

        # Encoder
        self.inc = DoubleConv(in_channels, f)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f, f * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f * 2, f * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f * 4, f * 8))

        # Bottleneck
        self.bottleneck = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f * 8, f * 16))

        # Attention Gates
        self.ag1 = AttentionGate(F_g=f * 8, F_l=f * 8, F_int=f * 4)
        self.ag2 = AttentionGate(F_g=f * 4, F_l=f * 4, F_int=f * 2)
        self.ag3 = AttentionGate(F_g=f * 2, F_l=f * 2, F_int=f)
        self.ag4 = AttentionGate(F_g=f, F_l=f, F_int=f // 2)

        # Decoder
        self.up1 = nn.ConvTranspose2d(f * 16, f * 8, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(f * 16, f * 8)

        self.up2 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(f * 8, f * 4)

        self.up3 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(f * 4, f * 2)

        self.up4 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.conv_up4 = DoubleConv(f * 2, f)

        # Output Layer
        self.outc = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        b = self.bottleneck(x4)

        u1 = self.up1(b)
        x4_attn = self.ag1(g=u1, x=x4)
        u1 = torch.cat([x4_attn, u1], dim=1)
        d1 = self.conv_up1(u1)

        u2 = self.up2(d1)
        x3_attn = self.ag2(g=u2, x=x3)
        u2 = torch.cat([x3_attn, u2], dim=1)
        d2 = self.conv_up2(u2)

        u3 = self.up3(d2)
        x2_attn = self.ag3(g=u3, x=x2)
        u3 = torch.cat([x2_attn, u3], dim=1)
        d3 = self.conv_up3(u3)

        u4 = self.up4(d3)
        x1_attn = self.ag4(g=u4, x=x1)
        u4 = torch.cat([x1_attn, u4], dim=1)
        d4 = self.conv_up4(u4)

        logits = self.outc(d4)
        return logits
