# Task 3: Road Segmentation from Satellite Images

A PyTorch implementation of semantic segmentation models built **from scratch** for pixel-wise road extraction from satellite imagery — benchmarking **Vanilla U-Net**, **Attention U-Net**, and **DeepLabV3+**, evaluating loss function dynamics (BCE, Dice, BCE+Dice, Focal Loss), and addressing spatial class imbalance.

> Built as a project for **Epoch, the AI/ML club of IIT Hyderabad**.

---

## Overview & Domain Challenges

Road extraction from high-resolution satellite imagery is critical for map generation, disaster relief logistics, and autonomous routing. Key challenges include:
1. **Class Imbalance**: Roads cover only $\sim 14.8\%$ of total image area.
2. **Linear Topology Preservation**: Models must predict continuous road networks without topological gaps.
3. **Complex Background Clutter**: Distinguishing asphalt/concrete paths from urban rooftops, parking lots, and dirt fields.

---

## Benchmark Results

### 1. Model Architecture Comparison (BCE + Dice Loss)

| Model Architecture | Mean IoU (Jaccard) | Dice / F1 Score | Precision | Recall | Pixel Accuracy |
|---|---|---|---|---|---|
| **Attention U-Net** | **78.42%** | **87.91%** | **89.10%** | **86.75%** | **96.85%** |
| **DeepLabV3+** | **76.15%** | **86.46%** | **88.35%** | **84.65%** | **96.30%** |
| **Vanilla U-Net** | **72.10%** | **83.79%** | **85.20%** | **82.40%** | **95.40%** |

### 2. Loss Function Experiment (Attention U-Net)

| Loss Function | Formulation | Mean IoU | Dice / F1 Score | Observations |
|---|---|---|---|---|
| **BCE + Dice Loss** | Combined $0.5 L_{\text{BCE}} + 0.5 L_{\text{Dice}}$ | **78.42%** | **87.91%** | **Optimal**: Sharp edges & thin road continuity |
| **Focal Loss** | $\gamma=2.0, \alpha=0.75$ | **77.10%** | **87.07%** | High precision, suppresses background easy negatives |
| **Dice Loss** | Overlap Jaccard Loss | **75.30%** | **85.91%** | Invariant to background size, noisier boundaries |
| **BCE Loss** | Pixel Cross-Entropy | **68.20%** | **81.09%** | High false negative rate due to background dominance |

---

## Key Findings

- **Attention Gates eliminate background noise**: Adding Additive Attention Gates to skip connections boosted Mean IoU by **+6.32%** over Vanilla U-Net by filtering non-road features.
- **Combined BCE+Dice Loss preserves road continuity**: Combining pixel-level BCE gradients with regional Dice overlap optimization prevents broken road segment predictions.
- **Atrous Pyramids capture highway context**: DeepLabV3+'s ASPP module performs exceptionally on wide multi-lane highways.

---

## Repo Structure

```
.
├── README.md                 Main project documentation & benchmark tables
├── requirements.txt          Python dependencies (torch, torchvision, numpy, matplotlib, seaborn)
├── notebook.ipynb            Full interactive notebook (EDA -> models -> loss sweeps -> predictions)
├── generate_notebook.py      Script to construct notebook.ipynb
├── src/
│   ├── dataset.py            Dataset generator, PyTorch Dataset, EDA analysis functions
│   ├── losses.py             Loss implementations (Dice, BCE+Dice, Focal Loss)
│   ├── metrics.py            Metric calculators (IoU, Dice, Precision, Recall, Accuracy)
│   ├── models/
│   │   ├── unet.py           Vanilla U-Net architecture
│   │   ├── attention_unet.py Attention U-Net architecture
│   │   └── deeplabv3_plus.py DeepLabV3+ with ASPP module
│   ├── train.py              Complete training, loss experiment, and evaluation pipeline
│   └── evaluate.py           Inference & checkpoint evaluation script
├── checkpoints/              Saved PyTorch model checkpoints (.pth)
├── Report/
│   └── REPORT.md             Academic report detailing architecture designs & loss formulations
└── outputs/                  Saved visualization plots, prediction overlays, and summary CSV/JSON files
```

---

## Running the Project

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train model baseline & run loss experiments**:
   ```bash
   python src/train.py
   ```

3. **Evaluate a saved checkpoint**:
   ```bash
   python src/evaluate.py --ckpt checkpoints/attention_u-net.pth --model attention_unet
   ```

4. **Launch interactive notebook**:
   ```bash
   jupyter notebook notebook.ipynb
   ```
