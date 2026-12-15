"""Unit tests for volta_flood real-data GeoAI modules."""

import numpy as np
import torch

from volta_flood.evaluate import (
    compute_segmentation_metrics,
    extract_patches,
    masked_bce_dice_loss,
    normalize_channels,
    stack_sar_dem_features,
)
from volta_flood.model import UNetFloodSeg
from volta_flood.stac_fetch import build_target_grid, compute_mndwi, compute_slope_deg


def test_target_grid_and_indices():
    transform, h, w = build_target_grid()
    assert h > 800 and w > 800
    assert abs(transform.a - 30.0) < 1.0
    mndwi = compute_mndwi(np.array([[0.3, 0.1]], dtype=np.float32), np.array([[0.1, 0.4]], dtype=np.float32))
    assert mndwi[0, 0] > 0.0 and mndwi[0, 1] < 0.0
    slope = compute_slope_deg(np.zeros((8, 8), dtype=np.float32), 30.0)
    assert np.allclose(slope, 0.0)


def test_unet_forward_and_loss():
    model = UNetFloodSeg(in_channels=8, base_channels=16)
    x = torch.randn(2, 8, 128, 128)
    logits = model(x)
    assert logits.shape == (2, 1, 128, 128)
    y = (torch.rand(2, 128, 128) > 0.8).float()
    mask = torch.ones(2, 128, 128)
    loss = masked_bce_dice_loss(logits, y, mask)
    assert torch.isfinite(loss) and loss.item() > 0.0


def test_stack_patches_and_metrics():
    h, w = 256, 256
    cube = {k: np.ones((h, w), dtype=np.float32) for k in ["pre_vv", "pre_vh", "post_vv", "post_vh", "delta_vv", "delta_vh", "dem", "slope"]}
    x = stack_sar_dem_features(cube)
    assert x.shape == (8, h, w)
    xn, _, _ = normalize_channels(x)
    assert np.isfinite(xn).all()
    xs, ys, ms = extract_patches(xn, np.ones((h, w)), np.ones((h, w)), patch_size=128, stride=64)
    assert xs.shape[0] == 9 and ys.shape == (9, 128, 128) and ms.shape == (9, 128, 128)
    metrics = compute_segmentation_metrics(np.array([1, 0, 1, 0]), np.array([0.9, 0.1, 0.8, 0.2]))
    assert metrics["iou"] == 1.0 and metrics["f1"] == 1.0
