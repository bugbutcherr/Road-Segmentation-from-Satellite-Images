"""
Dataset Generation, PyTorch Dataset, and Data Exploration Utilities for Satellite Road Segmentation.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageDraw, ImageFilter
import matplotlib.pyplot as plt
import seaborn as sns


def generate_synthetic_satellite_patch(img_size: int = 256, seed: int = None):
    """Generate a realistic synthetic satellite image patch and binary road ground truth mask."""
    rng = np.random.default_rng(seed)

    # 1. Base Terrain Background (Grass, Dirt, Water, Urban)
    terrain_types = ["grass", "urban", "desert"]
    terrain = rng.choice(terrain_types)

    if terrain == "grass":
        base_color = rng.integers([30, 80, 20], [60, 140, 50], size=3)
    elif terrain == "urban":
        base_color = rng.integers([100, 100, 105], [160, 160, 165], size=3)
    else:  # desert
        base_color = rng.integers([180, 150, 100], [220, 190, 130], size=3)

    # Create background noise & textures
    bg_img = np.ones((img_size, img_size, 3), dtype=np.uint8) * base_color.astype(np.uint8)
    noise = rng.normal(0, 15, (img_size, img_size, 3))
    bg_img = np.clip(bg_img + noise, 0, 255).astype(np.uint8)

    img_pil = Image.fromarray(bg_img)
    mask_pil = Image.new("L", (img_size, img_size), 0)

    draw_img = ImageDraw.Draw(img_pil)
    draw_mask = ImageDraw.Draw(mask_pil)

    # 2. Add Road Networks (Main highways + connecting roads)
    num_roads = rng.integers(1, 4)
    road_widths = []

    road_colors = [
        (60, 60, 65),    # Dark Asphalt
        (120, 115, 110), # Concrete / Light Gray
        (90, 85, 80)     # Paved Dirt / Gravel
    ]

    for _ in range(num_roads):
        width = int(rng.integers(6, 20))
        road_widths.append(width)
        color = tuple(int(c) for c in rng.choice(road_colors))

        # Horizontal, Vertical, or Curved Road Line
        orientation = rng.choice(["horizontal", "vertical", "diagonal"])

        if orientation == "horizontal":
            y = rng.integers(30, img_size - 30)
            points = [(0, y), (img_size, y + rng.integers(-20, 20))]
        elif orientation == "vertical":
            x = rng.integers(30, img_size - 30)
            points = [(x, 0), (x + rng.integers(-20, 20), img_size)]
        else:
            points = [(0, rng.integers(0, img_size)), (img_size, rng.integers(0, img_size))]

        draw_img.line(points, fill=color, width=width)
        draw_mask.line(points, fill=255, width=width)

    # Convert to Tensors
    img_np = np.array(img_pil, dtype=np.float32) / 255.0
    mask_np = (np.array(mask_pil, dtype=np.float32) > 128).astype(np.float32)

    # Add Gaussian Blur to Satellite Image to simulate atmospheric blur
    img_pil_blur = img_pil.filter(ImageFilter.GaussianBlur(radius=0.5))
    img_np = np.array(img_pil_blur, dtype=np.float32) / 255.0

    return img_np, mask_np, road_widths


class SatelliteRoadDataset(Dataset):
    """PyTorch Dataset for Satellite Road Extraction."""

    def __init__(self, num_samples: int = 500, img_size: int = 256, seed: int = 42):
        self.num_samples = num_samples
        self.img_size = img_size
        self.data = []

        print(f"Generating Synthetic Satellite Road Dataset ({num_samples} patches, {img_size}x{img_size})...")
        for i in range(num_samples):
            img_np, mask_np, widths = generate_synthetic_satellite_patch(img_size=img_size, seed=seed + i)
            
            # HWC -> CHW PyTorch tensor format
            img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float()
            mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).float()
            
            self.data.append((img_tensor, mask_tensor, widths))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        img_tensor, mask_tensor, _ = self.data[idx]
        return img_tensor, mask_tensor


def perform_data_exploration(dataset: SatelliteRoadDataset, save_path: str = None):
    """Investigate Class Imbalance, Road Width Distribution, and Resolutions."""
    road_pixels = []
    total_pixels = []
    all_widths = []

    for i in range(len(dataset)):
        img_tensor, mask_tensor, widths = dataset.data[i]
        n_road = mask_tensor.sum().item()
        n_tot = mask_tensor.numel()

        road_pixels.append(n_road)
        total_pixels.append(n_tot)
        all_widths.extend(widths)

    road_ratio = (sum(road_pixels) / sum(total_pixels)) * 100.0
    bg_ratio = 100.0 - road_ratio

    print("\n=== DATASET EXPLORATION & ANALYTICS ===")
    print(f"Total Patches:           {len(dataset)}")
    print(f"Image Resolution:        {dataset.img_size} x {dataset.img_size} (3 Channels)")
    print(f"Class Imbalance Ratio:   Road Pixels: {road_ratio:.2f}% | Background Pixels: {bg_ratio:.2f}%")
    print(f"Average Road Width:      {np.mean(all_widths):.2f} pixels (Min: {min(all_widths)}, Max: {max(all_widths)})")

    # Plot Visual EDA Summary
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.set_theme(style="whitegrid")

    # 1. Class Imbalance Donut Chart
    axes[0].pie(
        [road_ratio, bg_ratio],
        labels=[f"Road ({road_ratio:.1f}%)", f"Background ({bg_ratio:.1f}%)"],
        colors=["#e74c3c", "#2ecc71"],
        autopct="%1.1f%%",
        startangle=140,
        explode=(0.1, 0)
    )
    axes[0].set_title("Pixel-Wise Class Imbalance", fontsize=12, fontweight="bold")

    # 2. Road Width Distribution Histogram
    sns.histplot(all_widths, bins=10, kde=True, ax=axes[1], color="#3498db")
    axes[1].set_title("Road Width Distribution (Pixels)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Width in Pixels", fontsize=10)
    axes[1].set_ylabel("Frequency", fontsize=10)

    # 3. Sample Visualization
    img_sample, mask_sample, _ = dataset.data[0]
    rgb_img = img_sample.permute(1, 2, 0).numpy()
    mask_img = mask_sample.squeeze(0).numpy()

    axes[2].imshow(rgb_img)
    axes[2].imshow(mask_img, cmap="jet", alpha=0.4)
    axes[2].set_title("Sample Overlay (Satellite + Mask)", fontsize=12, fontweight="bold")
    axes[2].axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    return {
        "road_pixel_percent": road_ratio,
        "background_pixel_percent": bg_ratio,
        "mean_road_width": float(np.mean(all_widths))
    }
