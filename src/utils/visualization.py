"""Visualization helpers (Section 42): overlays and multi-panel figures
saved to disk for research evaluation, rather than only ever screenshotted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils.image_utils import mask_tensor_to_uint8, tensor_to_uint8_image


def make_overlay(image_uint8: np.ndarray, mask_uint8: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Red-tinted overlay of a binary/probability mask on top of the image."""
    image = image_uint8.astype(np.float32) / 255.0
    mask = mask_uint8.astype(np.float32) / 255.0

    red_layer = np.zeros_like(image)
    red_layer[..., 0] = 1.0  # red channel

    mask_3c = mask[..., None]
    overlay = image * (1 - alpha * mask_3c) + red_layer * (alpha * mask_3c)
    return (np.clip(overlay, 0, 1) * 255).astype(np.uint8)


def save_result_figure(
    image_tensor,
    pred_mask_tensor,
    reliability_tensor,
    save_path: str | Path,
    gt_mask_tensor: Optional[object] = None,
    title: Optional[str] = None,
) -> None:
    """Saves a panel figure: Original | Predicted mask | (GT mask) | Overlay | Reliability."""
    image = tensor_to_uint8_image(image_tensor)
    pred_mask = mask_tensor_to_uint8(pred_mask_tensor)
    reliability = mask_tensor_to_uint8(reliability_tensor)
    overlay = make_overlay(image, pred_mask)

    panels = [("Original", image), ("Predicted Mask", pred_mask)]
    if gt_mask_tensor is not None:
        panels.append(("Ground Truth", mask_tensor_to_uint8(gt_mask_tensor)))
    panels.append(("Overlay", overlay))
    panels.append(("Reliability", reliability))

    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
    if len(panels) == 1:
        axes = [axes]

    for ax, (name, arr) in zip(axes, panels):
        cmap = "gray" if arr.ndim == 2 else None
        ax.imshow(arr, cmap=cmap)
        ax.set_title(name)
        ax.axis("off")

    if title:
        fig.suptitle(title)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
