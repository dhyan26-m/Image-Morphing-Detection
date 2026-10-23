#!/usr/bin/env python3
"""Run the held-out test set through a trained checkpoint and save metrics.

Usage:
    python scripts/evaluate.py [--config config.yaml] [--checkpoint PATH]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from src.config import load_config
from src.dataset.casia import build_dataloader
from src.dataset.split import load_split
from src.models.tru_mvss import TruMVSS
from src.seed import get_device, set_seed
from src.training.checkpoint import load_checkpoint
from src.training.validate import validate_one_epoch


def save_confusion_matrix(cm: list[list[int]], save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Real", "Fake"],
                yticklabels=["Real", "Fake"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = get_device()

    checkpoint_path = args.checkpoint or cfg.checkpoint.path
    if not Path(checkpoint_path).exists():
        print(f"No checkpoint found at {checkpoint_path}. Train the model first.")
        sys.exit(1)

    test_samples = load_split(Path(cfg.paths.splits_dir) / "test.json")
    print(f"Test samples: {len(test_samples)}")

    test_loader = build_dataloader(
        test_samples,
        image_size=cfg.data.image_size,
        batch_size=cfg.training.batch_size,
        train=False,
        num_workers=cfg.training.num_workers,
    )

    model = TruMVSS(pretrained=False, normalize_rgb=cfg.data.normalize).to(device)
    checkpoint = load_checkpoint(checkpoint_path, model, map_location=device)
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch')}, val_loss={checkpoint.get('val_loss'):.4f}")

    loss_weights = {
        "cls_weight": cfg.loss.classification_weight,
        "bce_weight": cfg.loss.bce_weight,
        "dice_weight": cfg.loss.dice_weight,
    }

    metrics = validate_one_epoch(
        model, test_loader, device,
        loss_weights=loss_weights,
        mask_threshold=cfg.inference.mask_threshold,
    )

    print("\n=== Classification ===")
    cls = metrics["classification"]
    print(f"Accuracy:  {cls['accuracy']:.4f}")
    print(f"Precision: {cls['precision']:.4f}")
    print(f"Recall:    {cls['recall']:.4f}")
    print(f"F1:        {cls['f1']:.4f}")

    print("\n=== Localization ===")
    loc = metrics["localization"]
    for key, value in loc.items():
        print(f"{key}: {value}")

    reports_dir = Path(cfg.paths.outputs_dir) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    (reports_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    save_confusion_matrix(cls["confusion_matrix"], reports_dir / "confusion_matrix.png")

    print(f"\nSaved metrics to {reports_dir / 'test_metrics.json'}")
    print(f"Saved confusion matrix to {reports_dir / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
