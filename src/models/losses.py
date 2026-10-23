"""Combined classification + localization loss (Sections 21-23).

Total = cls_weight * CrossEntropy + bce_weight * BCE + dice_weight * Dice
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits).flatten(1)
    targets = targets.flatten(1)

    intersection = (probs * targets).sum(dim=1)
    denominator = probs.sum(dim=1) + targets.sum(dim=1)

    dice = (2 * intersection + eps) / (denominator + eps)
    return 1 - dice.mean()


def compute_loss(
    outputs: dict,
    labels: torch.Tensor,
    masks: torch.Tensor,
    cls_weight: float = 1.0,
    bce_weight: float = 1.0,
    dice_weight: float = 1.0,
    class_weights: Optional[torch.Tensor] = None,
) -> dict:
    class_loss = F.cross_entropy(outputs["class_logits"], labels, weight=class_weights)

    mask_loss = F.binary_cross_entropy_with_logits(outputs["mask_logits"], masks)

    d_loss = dice_loss(outputs["mask_logits"], masks)

    total = cls_weight * class_loss + bce_weight * mask_loss + dice_weight * d_loss

    return {
        "total": total,
        "classification": class_loss,
        "bce": mask_loss,
        "dice": d_loss,
    }
