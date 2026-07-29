"""
DeepLabV3+ Architecture Implemented from Scratch in PyTorch.
Ref: Chen et al., "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation"
Uses Atrous Spatial Pyramid Pooling (ASPP) to capture multi-scale context for road networks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ASPPConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, dilation: int):
        modules = [
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ]
        super().__init__(*modules)


class ASPPPooling(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        size = x.shape[-2:]
        for mod in self:
            x = mod(x)
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling Module."""

    def __init__(self, in_channels: int, out_channels: int = 256, rates: list = [1, 6, 12, 18]):
        super().__init__()
        modules = []
        # 1x1 conv
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ))

        # Atrous convs
        for rate in rates[1:]:
            modules.append(ASPPConv(in_channels, out_channels, rate))

        # Image pooling
        modules.append(ASPPPooling(in_channels, out_channels))

        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(modules) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )

    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res = torch.cat(res, dim=1)
        return self.project(res)


class DeepLabV3Plus(nn.Module):
    """DeepLabV3+ Model with ASPP for Road Extraction."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_features: int = 32):
        super().__init__()
        f = base_features

        # Simple CNN Encoder Backbone
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, f, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(f),
            nn.ReLU(inplace=True),
            nn.Conv2d(f, f, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(f),
            nn.ReLU(inplace=True)
        )

        self.low_level_layer = nn.Sequential(
            nn.Conv2d(f, f * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(f * 2),
            nn.ReLU(inplace=True)
        )

        self.high_level_layer = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(f * 2, f * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(f * 4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(f * 4, f * 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(f * 8),
            nn.ReLU(inplace=True)
        )

        # ASPP Module on high-level features
        self.aspp = ASPP(in_channels=f * 8, out_channels=f * 4, rates=[1, 6, 12, 18])

        # Low-level projection
        self.project_low = nn.Sequential(
            nn.Conv2d(f * 2, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )

        # Decoder Fusion
        self.decoder = nn.Sequential(
            nn.Conv2d(f * 4 + 48, f * 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(f * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Conv2d(f * 4, f * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(f * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(f * 2, out_channels, 1)
        )

    def forward(self, x):
        input_size = x.shape[-2:]

        low_level_feat = self.stem(x)
        low_level_feat = self.low_level_layer(low_level_feat)  # Stride 2

        high_level_feat = self.high_level_layer(low_level_feat) # Stride 8

        aspp_feat = self.aspp(high_level_feat)
        aspp_upsampled = F.interpolate(aspp_feat, size=low_level_feat.shape[-2:], mode='bilinear', align_corners=False)

        low_projected = self.project_low(low_level_feat)

        fused = torch.cat([aspp_upsampled, low_projected], dim=1)
        decoded = self.decoder(fused)

        logits = F.interpolate(decoded, size=input_size, mode='bilinear', align_corners=False)
        return logits
