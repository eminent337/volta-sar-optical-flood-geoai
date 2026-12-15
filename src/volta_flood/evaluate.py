"""
Spatial-block patch extraction, training, evaluation metrics, and visualization.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


def stack_sar_dem_features(cube: Dict[str, np.ndarray]) -> np.ndarray:
    """Stack 8 real SAR + DEM channels: (8, H, W) float32."""
    chans = [
        cube["pre_vv"],
        cube["pre_vh"],
        cube["post_vv"],
        cube["post_vh"],
        cube["delta_vv"],
        cube["delta_vh"],
        cube["dem"],
        cube["slope"],
    ]
    x = np.stack(chans, axis=0).astype(np.float32)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def normalize_channels(x: np.ndarray, mean: np.ndarray | None = None, std: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if mean is None:
        mean = x.mean(axis=(1, 2), keepdims=True)
    if std is None:
        std = np.maximum(x.std(axis=(1, 2), keepdims=True), 1e-4)
    return ((x - mean) / std).astype(np.float32), mean, std


def compute_segmentation_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(np.uint8)
    y_t = y_true.astype(np.uint8)
    tp = int(np.sum((y_pred == 1) & (y_t == 1)))
    fp = int(np.sum((y_pred == 1) & (y_t == 0)))
    fn = int(np.sum((y_pred == 0) & (y_t == 1)))
    tn = int(np.sum((y_pred == 0) & (y_t == 0)))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    iou = tp / max(tp + fp + fn, 1)
    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    return {
        "iou": float(iou),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": float(acc),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def extract_patches(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    patch_size: int = 128,
    stride: int = 64,
    min_valid_frac: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, h, w = x.shape
    xs, ys, ms = [], [], []
    for r in range(0, h - patch_size + 1, stride):
        for c in range(0, w - patch_size + 1, stride):
            m = mask[r : r + patch_size, c : c + patch_size]
            if m.mean() >= min_valid_frac:
                xs.append(x[:, r : r + patch_size, c : c + patch_size])
                ys.append(y[r : r + patch_size, c : c + patch_size])
                ms.append(m)
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32), np.array(ms, dtype=np.float32)


def masked_bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, pos_weight: float = 1.0) -> torch.Tensor:
    bce_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([pos_weight], device=logits.device))
    bce = (bce_fn(logits.squeeze(1), targets) * mask).sum() / torch.clamp(mask.sum(), min=1.0)
    probs = torch.sigmoid(logits.squeeze(1)) * mask
    t_masked = targets * mask
    inter = (probs * t_masked).sum()
    dice = 1.0 - (2.0 * inter + 1e-4) / (probs.sum() + t_masked.sum() + 1e-4)
    return 0.85 * bce + 0.15 * dice
