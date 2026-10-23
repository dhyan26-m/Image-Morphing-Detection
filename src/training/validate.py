"""Validation pass: loss + the full metric set from Section 28.

Deliberately reports both classification and localization metrics --
the guide is explicit that a model can look good on accuracy alone while
producing poor localization, and validation should never hide that.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import MetricTracker
from src.models.losses import compute_loss


@torch.no_grad()
def validate_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_weights: dict,
    class_weights: torch.Tensor | None = None,
    mask_threshold: float = 0.5,
) -> dict:
    model.eval()

    running_loss = 0.0
    tracker = MetricTracker(mask_threshold=mask_threshold)

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        outputs = model(images)
        losses = compute_loss(outputs, labels, masks, class_weights=class_weights, **loss_weights)
        running_loss += losses["total"].item()

        tracker.update(outputs, labels, masks)

    n_batches = max(len(loader), 1)
    metrics = tracker.compute()
    metrics["loss"] = running_loss / n_batches
    return metrics
