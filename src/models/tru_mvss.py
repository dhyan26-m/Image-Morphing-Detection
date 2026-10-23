"""The complete TruMVSS model (Section 20), assembled from the modular
pieces in forensic.py, fusion.py and decoder.py.

Two deliberate corrections vs. the guide's literal skeleton code, both
called out inline below:

1. Shape bug fix -- `f1` (ForensicCNN's first output) is at the *input's*
   full resolution (224x224), not at `r1`'s resolution (56x56, after the
   ResNet stem's 4x downsampling). The guide's Section 13/20 code
   concatenates f1 into the fusion tensor without resizing it first, which
   throws a shape-mismatch error the moment `forward` is actually run. We
   resize f1 to `target_size` exactly like f2/f3/r2/r3/r4 are already
   resized. This is a straightforward extension of the guide's own
   resize-to-target-scale approach in Section 13, not a design change.

2. ImageNet normalization -- the guide's dataset class (Section 24) only
   calls `to_tensor`, with no mean/std normalization, which would hurt a
   pretrained-ResNet RGB branch's accuracy. Rather than changing the
   dataset contract, normalization is applied here, internally, to the
   copy of the input that feeds the ResNet stem. The forensic branch still
   sees the raw [0, 1] image, since normalizing before the high-pass
   filters would change what those filters respond to. Set
   `normalize_rgb=False` to disable and match the guide's code exactly.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from src.models.decoder import ClassificationHead, DecoderBlock
from src.models.forensic import ForensicCNN, ForensicFilter, Projection
from src.models.fusion import FusionBlock, resize_to

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _build_resnet18_backbone(pretrained: bool) -> nn.Module:
    if not pretrained:
        return resnet18(weights=None)
    try:
        return resnet18(weights=ResNet18_Weights.DEFAULT)
    except Exception as exc:  # e.g. no internet access to download weights
        print(
            f"[TruMVSS] Could not download pretrained ResNet-18 weights ({exc}). "
            "Falling back to random initialization -- classification/localization "
            "quality will be substantially worse until this is fixed."
        )
        return resnet18(weights=None)


class TruMVSS(nn.Module):
    def __init__(self, pretrained: bool = True, normalize_rgb: bool = True):
        super().__init__()

        self.normalize_rgb = normalize_rgb
        self.register_buffer("rgb_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        backbone = _build_resnet18_backbone(pretrained)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.forensic_filter = ForensicFilter()
        self.forensic_cnn = ForensicCNN()

        self.r1_proj = Projection(64, 64)
        self.r2_proj = Projection(128, 64)
        self.r3_proj = Projection(256, 64)
        self.r4_proj = Projection(512, 64)

        self.f1_proj = Projection(32, 64)
        self.f2_proj = Projection(64, 64)
        self.f3_proj = Projection(128, 64)

        fusion_channels = 7 * 64
        self.fusion = FusionBlock(fusion_channels, 256)

        self.classifier = ClassificationHead(256)

        self.decoder1 = DecoderBlock(256, 64, 128)
        self.decoder2 = DecoderBlock(128, 64, 64)
        self.decoder3 = DecoderBlock(64, 64, 32)

        self.mask_head = nn.Conv2d(32, 1, kernel_size=1)
        self.reliability_head = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> dict:
        input_size = x.shape[-2:]

        # --- RGB branch ---
        rgb_in = (x - self.rgb_mean) / self.rgb_std if self.normalize_rgb else x
        x0 = self.stem(rgb_in)
        r1 = self.layer1(x0)
        r2 = self.layer2(r1)
        r3 = self.layer3(r2)
        r4 = self.layer4(r3)

        # --- Forensic branch (always sees the raw, unnormalized image) ---
        forensic = self.forensic_filter(x)
        f1, f2, f3 = self.forensic_cnn(forensic)

        # --- Project every scale to a common channel width ---
        r1 = self.r1_proj(r1)
        r2 = self.r2_proj(r2)
        r3 = self.r3_proj(r3)
        r4 = self.r4_proj(r4)

        f1 = self.f1_proj(f1)
        f2 = self.f2_proj(f2)
        f3 = self.f3_proj(f3)

        # --- Multi-scale fusion: bring every scale to r1's resolution ---
        # NOTE: f1 is included in this resize (fix #1 described in the
        # module docstring) -- it starts at the input's full resolution,
        # not r1's.
        features = [
            r1,
            resize_to(r2, r1),
            resize_to(r3, r1),
            resize_to(r4, r1),
            resize_to(f1, r1),
            resize_to(f2, r1),
            resize_to(f3, r1),
        ]
        fused = torch.cat(features, dim=1)
        fused = self.fusion(fused)

        # --- Classification ---
        class_logits = self.classifier(fused)

        # --- Localization decoder ---
        d1 = self.decoder1(fused, r1)
        d2 = self.decoder2(d1, r1)
        d3 = self.decoder3(d2, r1)

        mask_logits = self.mask_head(d3)
        reliability_logits = self.reliability_head(d3)

        mask_logits = F.interpolate(mask_logits, size=input_size, mode="bilinear", align_corners=False)
        reliability_logits = F.interpolate(
            reliability_logits, size=input_size, mode="bilinear", align_corners=False
        )

        return {
            "class_logits": class_logits,
            "mask_logits": mask_logits,
            "reliability_logits": reliability_logits,
        }
