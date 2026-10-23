"""Pixel-level localization metrics (Sections 29-30).

`union == 0` (both prediction and ground truth are all-background) is
treated as IoU/Dice = 1.0, i.e. "correctly predicted nothing." This
convention is stated explicitly here rather than buried in code, per the
guide's own warning not to quietly pick whatever convention flatters the
number.
"""

from __future__ import annotations

import torch


def calculate_iou(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.bool()
    target = target.bool()

    intersection = (pred & target).sum().item()
    union = (pred | target).sum().item()

    if union == 0:
        return 1.0
    return intersection / union


def calculate_dice(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    pred = pred.float()
    target = target.float()

    intersection = (pred * target).sum().item()
    denom = pred.sum().item() + target.sum().item()

    if denom == 0:
        return 1.0
    return (2 * intersection + eps) / (denom + eps)


def pixel_confusion_counts(pred: torch.Tensor, target: torch.Tensor) -> dict:
    pred = pred.bool()
    target = target.bool()

    tp = (pred & target).sum().item()
    fp = (pred & ~target).sum().item()
    fn = (~pred & target).sum().item()
    tn = (~pred & ~target).sum().item()

    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def precision_recall_f1_from_counts(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def pixel_accuracy_from_counts(tp: int, fp: int, fn: int, tn: int) -> float:
    total = tp + fp + fn + tn
    return (tp + tn) / total if total > 0 else 0.0
