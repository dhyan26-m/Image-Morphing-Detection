"""Multi-scale feature fusion (Sections 13-15).

FusionBlock (concatenation + conv) is the default used by TruMVSS.
GatedFusion is kept available for the ablation study in Section 46 -- it
is not wired into the main model by default, since the guide frames it as
a possible later upgrade rather than the baseline.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def resize_to(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)


class FusionBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 256):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class GatedFusion(nn.Module):
    """Learns how much RGB vs. forensic evidence to trust, per pixel."""

    def __init__(self, rgb_channels: int, forensic_channels: int, out_channels: int):
        super().__init__()
        total = rgb_channels + forensic_channels
        self.gate = nn.Sequential(nn.Conv2d(total, out_channels, 1), nn.Sigmoid())
        self.proj = nn.Conv2d(total, out_channels, 1)

    def forward(self, rgb: torch.Tensor, forensic: torch.Tensor) -> torch.Tensor:
        x = torch.cat([rgb, forensic], dim=1)
        return self.proj(x) * self.gate(x)
