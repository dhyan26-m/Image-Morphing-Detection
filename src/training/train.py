"""One training epoch (Section 27), with optional mixed precision (Section 33)."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from src.models.losses import compute_loss


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_weights: dict,
    class_weights: torch.Tensor | None = None,
    use_amp: bool = False,
    grad_clip_norm: float | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict:
    model.train()

    running = {"total": 0.0, "classification": 0.0, "bce": 0.0, "dice": 0.0}
    use_amp = use_amp and device.type == "cuda"
    if use_amp and scaler is None:
        scaler = torch.amp.GradScaler("cuda")

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                losses = compute_loss(
                    outputs, labels, masks, class_weights=class_weights, **loss_weights
                )
            scaler.scale(losses["total"]).backward()
            if grad_clip_norm:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            losses = compute_loss(
                outputs, labels, masks, class_weights=class_weights, **loss_weights
            )
            losses["total"].backward()
            if grad_clip_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        for key in running:
            running[key] += losses[key].item()

    n_batches = max(len(loader), 1)
    return {key: value / n_batches for key, value in running.items()}
