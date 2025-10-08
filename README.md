# Bi-Encoder Contrastive Learning for Fingerprint & Iris

Minimal README to get up and running.

## Overview
This repo trains **bi-encoder (Siamese) models** for:
- **Iris → Iris**
- **Fingerprint → Fingerprint**
- **Cross-modal Fingerprint ↔ Iris**

Backbones: **ResNet-50** and **Vision Transformer**  
Losses: **Contrastive** (pairwise) and a **BCE** variant for a single-image “squished” pipeline  
Hardware: single- or multi-GPU with **PyTorch DDP (NCCL)**

---

## Quick Start

### 1) Set up environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision tensorboard numpy pillow opencv-python tqdm
```

### 2) Prepare data
- Organize images **by subject** (unique IDs).
- Create subject-level **train/val/test** splits (e.g., 80/10/10).
- Build balanced **positive/negative** pairs per task:
  - *Iris↔Iris*: left–right pairs within subject (pos), cross-subject (neg)
  - *Fingerprint↔Fingerprint*: different fingers within subject (pos), cross-subject (neg)
  - *Cross-modal*: iris–fingerprint from same subject (pos), cross-subject (neg)
- (Optional) Use standardized splits via `--use_standardized_ids` if supported by the scripts.

### 3) Pick a starter script
**Iris (ResNet-50)**
```bash
python train_iris_blank_resnet.py --gpu_ids 0  # add more IDs for multi-GPU
```

**Iris (Vision Transformer)**
```bash
python train_iris_blank_transformer.py --gpu_ids 0 1
```

**Fingerprint (ResNet-50)**
```bash
python train_fingerprint_blank_resnet.py --gpu_ids 0
```

**Cross-modal (ResNet towers from scratch)**
```bash
python train_fingerprint_iris_blank_resnet.py --gpu_ids 0 1
```

**Cross-modal (dual towers initialized from single-trait runs)**
```bash
python train_fingerprint_iris_dual_siamese.py --gpu_ids 0 1
```

**Cross-modal (freeze pretrained towers, learn heads)**
> Edit the paths to your pretrained iris/fingerprint checkpoints inside the script.
```bash
python train_fingerprint_iris_dual_combined.py --gpu_ids 0 1
```

---

## Training Notes
- **DDP:** Scripts spawn one process per GPU; ensure CUDA/NCCL installed.
- **Transforms:** Moderate augments for train; deterministic eval.
- **Loss:** Contrastive (pairwise) or BCE for the single-image “squished” variant.
- **Checkpoints & Logs:** Run folders are auto-named (see `training_id.py`), with checkpoints and **TensorBoard** logs:
  ```bash
  tensorboard --logdir <run_dir>/tensorboard
  ```

---

## High-Level Results (from paper draft)
- **Iris→Iris (ResNet-50):** ROC AUC ≈ **0.91**
- **Fingerprint→Fingerprint:** Clear positive intra-subject signal
- **Cross-modal:** Slightly above chance; likely needs more data and/or stronger alignment

---

## Repo Map (entry points)
- `train_iris_blank_resnet.py`, `train_iris_blank_transformer.py`
- `train_fingerprint_blank_resnet.py`
- `train_fingerprint_iris_blank_resnet.py`, `train_fingerprint_iris_dual_siamese.py`, `train_fingerprint_iris_dual_combined.py`
- DDP trainers: `ddp_single_siamese_network.py`, `ddp_siamese_network_training.py`, `ddp_siamese_network_squished_training.py`
- Helpers: `training_id.py`

