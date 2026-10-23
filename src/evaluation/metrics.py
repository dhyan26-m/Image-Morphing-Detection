"""Accumulates classification + localization metrics over a full pass
through a dataloader, so callers only need one object per epoch/eval run.
"""

from __future__ import annotations

import torch

from src.evaluation.classification import compute_classification_metrics
from src.evaluation.localization import (
    calculate_dice,
    calculate_iou,
    pixel_accuracy_from_counts,
    pixel_confusion_counts,
    precision_recall_f1_from_counts,
)


class MetricTracker:
    def __init__(self, mask_threshold: float = 0.5):
        self.mask_threshold = mask_threshold
        self.y_true: list[int] = []
        self.y_pred: list[int] = []

        self._tp = self._fp = self._fn = self._tn = 0
        self.per_sample_iou: list[float] = []
        self.per_sample_dice: list[float] = []

    def update(self, outputs: dict, labels: torch.Tensor, masks: torch.Tensor) -> None:
        class_pred = outputs["class_logits"].argmax(dim=1)
        self.y_true.extend(labels.detach().cpu().tolist())
        self.y_pred.extend(class_pred.detach().cpu().tolist())

        mask_probs = torch.sigmoid(outputs["mask_logits"])
        mask_pred = mask_probs > self.mask_threshold
        mask_target = masks > 0.5

        for i in range(mask_pred.shape[0]):
            p = mask_pred[i, 0].detach().cpu()
            t = mask_target[i, 0].detach().cpu()

            counts = pixel_confusion_counts(p, t)
            self._tp += counts["tp"]
            self._fp += counts["fp"]
            self._fn += counts["fn"]
            self._tn += counts["tn"]

            self.per_sample_iou.append(calculate_iou(p, t))
            self.per_sample_dice.append(calculate_dice(p, t))

    def compute(self) -> dict:
        cls_metrics = compute_classification_metrics(self.y_true, self.y_pred)

        precision, recall, f1 = precision_recall_f1_from_counts(self._tp, self._fp, self._fn)
        pixel_acc = pixel_accuracy_from_counts(self._tp, self._fp, self._fn, self._tn)

        n = max(len(self.per_sample_iou), 1)
        mean_iou = sum(self.per_sample_iou) / n
        mean_dice = sum(self.per_sample_dice) / n

        return {
            "classification": cls_metrics,
            "localization": {
                "pixel_accuracy": pixel_acc,
                "pixel_precision": precision,
                "pixel_recall": recall,
                "pixel_f1": f1,
                "mean_iou": mean_iou,
                "mean_dice": mean_dice,
                "num_samples": len(self.per_sample_iou),
            },
        }
