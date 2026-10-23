"""Forensic branch: fixed high-pass filters feeding a small CNN.

Sections 8-10 of the project guide. Filters are fixed (non-learned) by
design -- they emphasize high-frequency artifacts (edges, noise
inconsistencies) that plain RGB features tend to wash out.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ForensicFilter(nn.Module):
    """Laplacian + Sobel-X + Sobel-Y + Laplacian-variant, applied to grayscale."""

    def __init__(self):
        super().__init__()

        kernels = torch.tensor(
            [
                [[[0, 1, 0], [1, -4, 1], [0, 1, 0]]],
                [[[1, 0, -1], [2, 0, -2], [1, 0, -1]]],
                [[[1, 2, 1], [0, 0, 0], [-1, -2, -1]]],
                [[[-1, 2, -1], [2, -4, 2], [-1, 2, -1]]],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("kernels", kernels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        return F.conv2d(gray, self.kernels, padding=1)


class ForensicCNN(nn.Module):
    """Small CNN over the fixed-filter output, returning three feature scales."""

    def __init__(self, in_channels: int = 4):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.conv1(x)
        f1 = x  # full input resolution, 32 channels

        x = F.max_pool2d(x, 2)
        x = self.conv2(x)
        f2 = x  # 1/2 resolution, 64 channels

        x = F.max_pool2d(x, 2)
        x = self.conv3(x)
        f3 = x  # 1/4 resolution, 128 channels

        return f1, f2, f3


class Projection(nn.Module):
    """1x1 conv to bring any branch's features to a common channel width."""

    def __init__(self, in_channels: int, out_channels: int = 128):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)
