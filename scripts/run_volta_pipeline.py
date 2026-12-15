#!/usr/bin/env python3
"""
End-to-end real-data Volta Flood GeoAI pipeline:
1. Fetch co-registered Sentinel-1 RTC (Aug & Oct 2023), Sentinel-2 L2A (Oct 2023),
   and Copernicus GLO-30 30m DEM over Lower Volta (Mepe-Sogakope, Ghana).
2. Spatial block split (North 60% train / South 40% holdout test).
3. Train PyTorch U-Net on GPU (CUDA) or CPU.
4. Evaluate IoU, F1, Precision, Recall, flooded area (km^2), and save 300 DPI plot.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from volta_flood.evaluate import (
    compute_segmentation_metrics,
    extract_patches,
    masked_bce_dice_loss,
    normalize_channels,
    stack_sar_dem_features,
)
from volta_flood.model import UNetFloodSeg
from volta_flood.stac_fetch import TARGET_RES_M, fetch_volta_cube


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    cube_path = ROOT_DIR / "data" / "volta_2023_real_cube.npz"
    if not cube_path.exists():
        print("Fetching real Sentinel-1, Sentinel-2, and Copernicus DEM cube from STAC/AWS...")
        fetch_volta_cube(cube_path)

    cube = dict(np.load(cube_path))
    x_raw = stack_sar_dem_features(cube)
    y = cube["water_label"].astype(np.float32)
    mask = cube["clear_mask"].astype(np.float32)
    _, h, w = x_raw.shape
    split_row = int(0.60 * h)

    # Fit normalization strictly on training region
    train_x_raw = x_raw[:, :split_row, :]
    _, mean, std = normalize_channels(train_x_raw)
    x_norm, _, _ = normalize_channels(x_raw, mean=mean, std=std)

    x_tr, y_tr, m_tr = extract_patches(
        x_norm[:, :split_row, :], y[:split_row, :], mask[:split_row, :], patch_size=128, stride=32, min_valid_frac=0.2
    )
    print(f"Cube: {h}x{w} @ {TARGET_RES_M:.0f}m | Train patches: {len(x_tr)} | Device: {args.device}")

    device = torch.device(args.device)
    model = UNetFloodSeg(in_channels=8, base_channels=32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr), torch.from_numpy(m_tr)),
        batch_size=args.batch_size,
        shuffle=True,
    )

    t0 = time.time()
    model.train()
    for epoch in range(1, args.epochs + 1):
        losses = []
        for xb, yb, mb in loader:
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            optimizer.zero_grad()
            loss = masked_bce_dice_loss(model(xb), yb, mb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        scheduler.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs} | loss={np.mean(losses):.4f}")
    train_sec = time.time() - t0

    # Full-scene tiled/padded inference
    model.eval()
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    x_pad = np.pad(x_norm, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    with torch.no_grad():
        logits = model(torch.from_numpy(x_pad[None, ...]).to(device))
        probs = torch.sigmoid(logits).squeeze().cpu().numpy()[:h, :w]

    # Select threshold on training clear pixels maximizing F1, then evaluate untouched holdout South 40%
    train_mask = mask[:split_row, :] > 0.5
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.3, 0.85, 12):
        m_tr_eval = compute_segmentation_metrics(y[:split_row, :][train_mask], probs[:split_row, :][train_mask], threshold=float(th))
        if m_tr_eval["f1"] > best_f1:
            best_f1, best_th = m_tr_eval["f1"], float(th)

    test_mask = mask[split_row:, :] > 0.5
    test_metrics = compute_segmentation_metrics(y[split_row:, :][test_mask], probs[split_row:, :][test_mask], threshold=best_th)
    test_metrics["threshold"] = round(best_th, 3)
    pixel_area_km2 = (TARGET_RES_M * TARGET_RES_M) / 1e6
    flooded_km2 = float(np.sum(probs >= best_th) * pixel_area_km2)
    test_metrics["flooded_area_km2"] = round(flooded_km2, 2)
    test_metrics["train_seconds"] = round(train_sec, 2)
    test_metrics["device"] = args.device
    if args.device == "cuda" and torch.cuda.is_available():
        test_metrics["gpu_name"] = torch.cuda.get_device_name(0)

    out_dir = ROOT_DIR / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=180)
    axes[0, 0].imshow(cube["pre_vv"], cmap="gray", vmin=-22, vmax=-2)
    axes[0, 0].set_title("Pre-Flood Sentinel-1 VV (2023-08-24, dB)")
    axes[0, 1].imshow(cube["post_vv"], cmap="gray", vmin=-22, vmax=-2)
    axes[0, 1].set_title("Peak-Flood Sentinel-1 VV (2023-10-23, dB)")
    axes[1, 0].imshow(cube["mndwi"], cmap="BrBG", vmin=-0.6, vmax=0.6)
    axes[1, 0].set_title("Sentinel-2 MNDWI Reference (2023-10-30)")
    axes[1, 1].imshow(probs, cmap="Blues", vmin=0.0, vmax=1.0)
    axes[1, 1].axhline(split_row, color="red", linestyle="--", linewidth=1.2, label="Train/Test Split")
    axes[1, 1].set_title(f"U-Net SAR+DEM Flood Prob (Test IoU={test_metrics['iou']:.3f}, F1={test_metrics['f1']:.3f})")
    axes[1, 1].legend(loc="upper right")
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "volta_flood_diagnostics.png", dpi=180)
    plt.close(fig)

    print("Holdout Test Metrics:", json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
