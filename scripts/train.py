#!/usr/bin/env python3
"""Full training entrypoint.

Usage:
    python scripts/train.py [--config config.yaml]

Requires data/splits/{train,val}.json -- run scripts/create_splits.py first.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.config import load_config
from src.dataset.casia import build_dataloader
from src.dataset.split import load_split
from src.models.tru_mvss import TruMVSS
from src.seed import get_device, record_environment, set_seed
from src.training.checkpoint import EarlyStopping, save_checkpoint
from src.training.train import train_one_epoch
from src.training.validate import validate_one_epoch
from src.utils.logger import HistoryLogger


def compute_class_weights(samples, override) -> torch.Tensor | None:
    if override is not None:
        return torch.tensor(list(override), dtype=torch.float32)

    n_real = sum(1 for s in samples if s.label == 0)
    n_fake = sum(1 for s in samples if s.label == 1)
    if n_real == 0 or n_fake == 0:
        return None

    total = n_real + n_fake
    # Inverse frequency, normalized so the weights average to 1.0.
    w_real = total / (2.0 * n_real)
    w_fake = total / (2.0 * n_fake)
    print(f"Class frequencies -- real: {n_real}, fake: {n_fake}. Using weights [{w_real:.3f}, {w_fake:.3f}].")
    return torch.tensor([w_real, w_fake], dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = get_device()
    print(f"Device: {device}")
    print(f"Environment: {record_environment()}")

    splits_dir = Path(cfg.paths.splits_dir)
    train_samples = load_split(splits_dir / "train.json")
    val_samples = load_split(splits_dir / "val.json")
    print(f"Train samples: {len(train_samples)} | Val samples: {len(val_samples)}")

    train_loader = build_dataloader(
        train_samples,
        image_size=cfg.data.image_size,
        batch_size=cfg.training.batch_size,
        train=True,
        num_workers=cfg.training.num_workers,
        aug_cfg=cfg.augmentation,
    )
    val_loader = build_dataloader(
        val_samples,
        image_size=cfg.data.image_size,
        batch_size=cfg.training.batch_size,
        train=False,
        num_workers=cfg.training.num_workers,
    )

    model = TruMVSS(
        pretrained=cfg.model.pretrained,
        normalize_rgb=cfg.data.normalize,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.optimizer.scheduler_factor,
        patience=cfg.optimizer.scheduler_patience,
    )

    class_weights = compute_class_weights(train_samples, cfg.loss.class_weights)
    if class_weights is not None:
        class_weights = class_weights.to(device)

    loss_weights = {
        "cls_weight": cfg.loss.classification_weight,
        "bce_weight": cfg.loss.bce_weight,
        "dice_weight": cfg.loss.dice_weight,
    }

    early_stopping = EarlyStopping(patience=cfg.training.early_stopping_patience, mode="min")
    checkpoint_path = cfg.checkpoint.path
    history = HistoryLogger(Path(cfg.paths.outputs_dir) / "training_history.json")

    for epoch in range(1, cfg.training.epochs + 1):
        start = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device,
            loss_weights=loss_weights,
            class_weights=class_weights,
            use_amp=cfg.training.use_amp,
            grad_clip_norm=cfg.training.grad_clip_norm,
        )

        val_metrics = validate_one_epoch(
            model, val_loader, device,
            loss_weights=loss_weights,
            class_weights=class_weights,
            mask_threshold=cfg.inference.mask_threshold,
        )

        scheduler.step(val_metrics["loss"])
        elapsed = time.time() - start

        print(
            f"Epoch {epoch:03d}/{cfg.training.epochs} | "
            f"train_loss={train_metrics['total']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['classification']['accuracy']:.4f} | "
            f"val_iou={val_metrics['localization']['mean_iou']:.4f} | "
            f"{elapsed:.1f}s"
        )

        history.log({
            "epoch": epoch,
            "train": train_metrics,
            "val_loss": val_metrics["loss"],
            "val_classification": val_metrics["classification"],
            "val_localization": val_metrics["localization"],
            "lr": optimizer.param_groups[0]["lr"],
        })

        is_best = early_stopping.step(val_metrics["loss"])
        if is_best:
            save_checkpoint(
                checkpoint_path, model, optimizer, epoch, val_metrics["loss"],
                extra={"config": dict(cfg)},
            )
            print(f"  -> new best checkpoint saved to {checkpoint_path}")

        if early_stopping.should_stop:
            print(f"Early stopping triggered after {epoch} epochs (patience={early_stopping.patience}).")
            break

    print("Training complete.")


if __name__ == "__main__":
    main()
