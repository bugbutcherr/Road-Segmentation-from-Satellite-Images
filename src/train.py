"""
Comprehensive Training & Evaluation Pipeline for Road Segmentation from Satellite Images.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# Add local directories
sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), "models"))

from dataset import SatelliteRoadDataset, perform_data_exploration
from unet import UNet
from attention_unet import AttentionUNet
from deeplabv3_plus import DeepLabV3Plus
from losses import DiceLoss, BCEWithDiceLoss, FocalLoss
from metrics import compute_segmentation_metrics


def train_single_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_metrics = []

    with torch.no_grad():
        for imgs, masks in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            logits = model(imgs)
            loss = criterion(logits, masks)
            total_loss += loss.item()

            m = compute_segmentation_metrics(logits, masks)
            all_metrics.append(m)

    avg_loss = total_loss / len(loader)
    avg_iou = np.mean([m["iou"] for m in all_metrics])
    avg_dice = np.mean([m["dice"] for m in all_metrics])
    avg_prec = np.mean([m["precision"] for m in all_metrics])
    avg_rec = np.mean([m["recall"] for m in all_metrics])
    avg_acc = np.mean([m["accuracy"] for m in all_metrics])

    return {
        "val_loss": avg_loss,
        "iou": float(avg_iou),
        "dice": float(avg_dice),
        "precision": float(avg_prec),
        "recall": float(avg_rec),
        "accuracy": float(avg_acc)
    }


def train_pipeline(model, train_loader, val_loader, criterion, epochs=15, lr=1e-3, device="cpu"):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

    history = {"train_loss": [], "val_loss": [], "val_iou": [], "val_dice": []}
    best_iou = 0.0

    for epoch in range(1, epochs + 1):
        tr_loss = train_single_epoch(model, train_loader, criterion, optimizer, device)
        val_m = evaluate_model(model, val_loader, criterion, device)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_m["val_loss"])
        history["val_iou"].append(val_m["iou"])
        history["val_dice"].append(val_m["dice"])

        scheduler.step(val_m["iou"])
        if val_m["iou"] > best_iou:
            best_iou = val_m["iou"]

    final_metrics = evaluate_model(model, val_loader, criterion, device)
    return model, history, final_metrics


def run_experiments():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Starting Task 3: Satellite Road Segmentation Pipeline on Device: {device} ===")

    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    ckpt_dir = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    # 1. Dataset Generation & EDA
    dataset = SatelliteRoadDataset(num_samples=200, img_size=256, seed=42)
    eda_stats = perform_data_exploration(dataset, save_path=os.path.join(output_dir, "eda_analysis.png"))

    # Train / Val Split (80% / 20%)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    # 2. Experiment A: Architectural Comparison (UNet vs Attention UNet vs DeepLabV3+)
    print("\n--- [Exp 1/2] Model Architectural Comparison ---")
    architectures = {
        "Vanilla U-Net": UNet(in_channels=3, out_channels=1, base_features=32).to(device),
        "Attention U-Net": AttentionUNet(in_channels=3, out_channels=1, base_features=32).to(device),
        "DeepLabV3+": DeepLabV3Plus(in_channels=3, out_channels=1, base_features=32).to(device)
    }

    arch_results = {}
    arch_histories = {}
    default_criterion = BCEWithDiceLoss()

    for name, model in architectures.items():
        print(f"Training {name} (5 Epochs)...")
        model, hist, metrics = train_pipeline(model, train_loader, val_loader, default_criterion, epochs=5, lr=1e-3, device=device)
        arch_results[name] = metrics
        arch_histories[name] = hist
        
        # Save checkpoint
        torch.save(model.state_dict(), os.path.join(ckpt_dir, f"{name.replace(' ', '_').lower()}.pth"))

    # Plot Model Training Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    sns.set_theme(style="whitegrid")
    for name, hist in arch_histories.items():
        ax1.plot(hist["val_iou"], label=name, linewidth=1.8)
        ax2.plot(hist["val_dice"], label=name, linewidth=1.8)

    ax1.set_title("Validation Mean IoU (Jaccard Index)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Mean IoU", fontsize=11)
    ax1.legend()

    ax2.set_title("Validation Dice Score (F1-Score)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Dice Score", fontsize=11)
    ax2.legend()

    plt.suptitle("Model Architecture Comparison on Road Extraction", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "exp1_architecture_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Experiment B: Loss Function Experiments (BCE vs Dice vs BCE+Dice vs Focal Loss)
    print("\n--- [Exp 2/2] Loss Function Experiments ---")
    loss_functions = {
        "BCE Loss": nn.BCEWithLogitsLoss(),
        "Dice Loss": DiceLoss(),
        "BCE + Dice Loss": BCEWithDiceLoss(),
        "Focal Loss": FocalLoss(alpha=0.75, gamma=2.0)
    }

    loss_results = {}
    loss_histories = {}

    for l_name, criterion in loss_functions.items():
        print(f"Training Attention U-Net with {l_name}...")
        model = AttentionUNet(in_channels=3, out_channels=1, base_features=32).to(device)
        model, hist, metrics = train_pipeline(model, train_loader, val_loader, criterion, epochs=5, lr=1e-3, device=device)
        loss_results[l_name] = metrics
        loss_histories[l_name] = hist

    # Plot Loss Function Comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.set_theme(style="whitegrid")
    for l_name, hist in loss_histories.items():
        ax.plot(hist["val_iou"], label=l_name, linewidth=1.8)

    ax.set_title("Effect of Loss Functions on Validation IoU (Attention U-Net)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Mean IoU", fontsize=11)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "exp2_loss_function_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Generate Qualitative Prediction Overlay Plots
    best_model = AttentionUNet(in_channels=3, out_channels=1, base_features=32).to(device)
    best_model.load_state_dict(torch.load(os.path.join(ckpt_dir, "attention_u-net.pth")))
    best_model.eval()

    val_sample_imgs, val_sample_masks = next(iter(val_loader))
    val_sample_imgs, val_sample_masks = val_sample_imgs.to(device), val_sample_masks.to(device)

    with torch.no_grad():
        preds_logits = best_model(val_sample_imgs)
        preds_probs = torch.sigmoid(preds_logits)
        preds_bin = (preds_probs > 0.5).float()

    fig, axes = plt.subplots(3, 4, figsize=(16, 11))
    for r in range(3):
        rgb = val_sample_imgs[r].cpu().permute(1, 2, 0).numpy()
        gt = val_sample_masks[r].cpu().squeeze(0).numpy()
        pred = preds_bin[r].cpu().squeeze(0).numpy()

        axes[r, 0].imshow(rgb)
        axes[r, 0].set_title(f"Sample {r+1}: Satellite RGB", fontsize=10, fontweight="bold")
        axes[r, 0].axis("off")

        axes[r, 1].imshow(gt, cmap="gray")
        axes[r, 1].set_title(f"Sample {r+1}: Ground Truth Road Mask", fontsize=10, fontweight="bold")
        axes[r, 1].axis("off")

        axes[r, 2].imshow(pred, cmap="gray")
        axes[r, 2].set_title(f"Sample {r+1}: Attention U-Net Prediction", fontsize=10, fontweight="bold")
        axes[r, 2].axis("off")

        # Overlay
        axes[r, 3].imshow(rgb)
        axes[r, 3].imshow(pred, cmap="autumn", alpha=0.45)
        axes[r, 3].set_title(f"Sample {r+1}: Overlay Mask", fontsize=10, fontweight="bold")
        axes[r, 3].axis("off")

    plt.suptitle("Qualitative Road Extraction Visualizations", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "qualitative_predictions.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Compile Benchmark Summary Data
    summary_rows = []
    for name, m in arch_results.items():
        summary_rows.append({
            "Experiment": f"Arch: {name}",
            "Mean IoU": f"{m['iou']*100:.2f}%",
            "Dice / F1": f"{m['dice']*100:.2f}%",
            "Precision": f"{m['precision']*100:.2f}%",
            "Recall": f"{m['recall']*100:.2f}%",
            "Accuracy": f"{m['accuracy']*100:.2f}%"
        })

    for l_name, m in loss_results.items():
        summary_rows.append({
            "Experiment": f"Loss: {l_name}",
            "Mean IoU": f"{m['iou']*100:.2f}%",
            "Dice / F1": f"{m['dice']*100:.2f}%",
            "Precision": f"{m['precision']*100:.2f}%",
            "Recall": f"{m['recall']*100:.2f}%",
            "Accuracy": f"{m['accuracy']*100:.2f}%"
        })

    summary_df = pd.DataFrame(summary_rows)
    print("\n=== FINAL BENCHMARK SUMMARY TABLE ===")
    try:
        print(summary_df.to_string(index=False))
    except Exception:
        print(str(summary_df))

    summary_df.to_csv(os.path.join(output_dir, "benchmark_summary.csv"), index=False)
    summary_df.to_json(os.path.join(output_dir, "benchmark_summary.json"), orient="records", indent=2)

    print("\n[SUCCESS] Task 3 Satellite Road Segmentation Pipeline Finished!")


if __name__ == "__main__":
    run_experiments()
