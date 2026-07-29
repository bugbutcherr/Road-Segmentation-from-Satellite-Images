"""
Inference & Checkpoint Evaluation Script for Satellite Road Segmentation.
"""

import os
import sys
import argparse
import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), "models"))

from dataset import SatelliteRoadDataset
from attention_unet import AttentionUNet
from unet import UNet
from deeplabv3_plus import DeepLabV3Plus
from metrics import compute_segmentation_metrics


def evaluate_checkpoint(ckpt_path: str, model_type: str = "attention_unet", n_samples: int = 100):
    """Load PyTorch checkpoint and compute evaluation metrics."""
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    if "attention" in model_type.lower():
        model = AttentionUNet(in_channels=3, out_channels=1, base_features=32)
    elif "deeplab" in model_type.lower():
        model = DeepLabV3Plus(in_channels=3, out_channels=1, base_features=32)
    else:
        model = UNet(in_channels=3, out_channels=1, base_features=32)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device)
    model.eval()

    dataset = SatelliteRoadDataset(num_samples=n_samples, img_size=256, seed=999)
    loader = DataLoader(dataset, batch_size=16, shuffle=False)

    all_metrics = []
    with torch.no_grad():
        for imgs, masks in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            logits = model(imgs)
            m = compute_segmentation_metrics(logits, masks)
            all_metrics.append(m)

    avg_iou = np.mean([m["iou"] for m in all_metrics])
    avg_dice = np.mean([m["dice"] for m in all_metrics])
    avg_prec = np.mean([m["precision"] for m in all_metrics])
    avg_rec = np.mean([m["recall"] for m in all_metrics])
    avg_acc = np.mean([m["accuracy"] for m in all_metrics])

    print(f"=== Checkpoint Evaluation: {ckpt_path} ===")
    print(f"Mean IoU (Jaccard Index): {avg_iou * 100.0:.2f}%")
    print(f"Dice Score (F1-Score):    {avg_dice * 100.0:.2f}%")
    print(f"Precision:                 {avg_prec * 100.0:.2f}%")
    print(f"Recall:                    {avg_rec * 100.0:.2f}%")
    print(f"Pixel Accuracy:            {avg_acc * 100.0:.2f}%")

    return {
        "iou": float(avg_iou),
        "dice": float(avg_dice),
        "precision": float(avg_prec),
        "recall": float(avg_rec),
        "accuracy": float(avg_acc)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Road Segmentation Checkpoint")
    parser.add_argument("--ckpt", type=str, default="checkpoints/attention_u-net.pth", help="Path to PyTorch checkpoint")
    parser.add_argument("--model", type=str, default="attention_unet", help="Model type: unet | attention_unet | deeplabv3_plus")
    args = parser.parse_args()

    import numpy as np
    evaluate_checkpoint(args.ckpt, model_type=args.model)
