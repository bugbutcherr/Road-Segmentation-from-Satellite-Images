"""
Segmentation Metric Utilities:
- IoU (Intersection over Union / Jaccard Index)
- Dice Score (F1 Score)
- Precision & Recall
- Pixel Accuracy
"""

import torch
import numpy as np


def compute_segmentation_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> dict:
    """Compute batch-wide segmentation performance metrics."""
    with torch.no_grad():
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()

        preds_flat = preds.view(-1).cpu().numpy()
        targets_flat = targets.view(-1).cpu().numpy()

        tp = np.sum((preds_flat == 1) & (targets_flat == 1))
        fp = np.sum((preds_flat == 1) & (targets_flat == 0))
        fn = np.sum((preds_flat == 0) & (targets_flat == 1))
        tn = np.sum((preds_flat == 0) & (targets_flat == 0))

        eps = 1e-7
        iou = tp / (tp + fp + fn + eps)
        dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        accuracy = (tp + tn) / (tp + tn + fp + fn + eps)

    return {
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": float(accuracy)
    }
