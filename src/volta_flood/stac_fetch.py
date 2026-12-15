"""
Fetch and co-register real Sentinel-1 RTC (VV/VH), Sentinel-2 L2A (B03, B08, B11, SCL),
and Copernicus GLO-30 DEM onto a common UTM 31N (EPSG:32631) 30m grid over the
Lower Volta River Basin (Mepe-Sogakope, Ghana).
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import rasterio
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds

VOLTA_BBOX = (0.45, 5.95, 0.70, 6.20)  # west, south, east, north (WGS84)
TARGET_CRS = "EPSG:32631"
TARGET_RES_M = 30.0

PRE_S1_ID = "S1A_IW_GRDH_1SDV_20230824T181022_20230824T181047_050021_0604A6_rtc"
POST_S1_ID = "S1A_IW_GRDH_1SDV_20231023T181023_20231023T181048_050896_06228D_rtc"
POST_S2_T30_ID = "S2A_MSIL2A_20231030T101141_R022_T30NZM_20241108T000202"
POST_S2_T31_ID = "S2A_MSIL2A_20231030T101141_R022_T31NBG_20231030T191104"


def sign_pc_href(href: str) -> str:
    url = "https://planetarycomputer.microsoft.com/api/sas/v1/sign?href=" + urllib.parse.quote(href, safe="")
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read())["href"]


def get_stac_item(collection: str, item_id: str) -> Dict:
    url = f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/{collection}/items/{item_id}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read())


def build_target_grid(
    bbox: Tuple[float, float, float, float] = VOLTA_BBOX,
    res_m: float = TARGET_RES_M,
) -> Tuple[rasterio.Affine, int, int]:
    left, bottom, right, top = transform_bounds("EPSG:4326", TARGET_CRS, *bbox)
    width = int(round((right - left) / res_m))
    height = int(round((top - bottom) / res_m))
    transform = transform_from_bounds(left, bottom, right, top, width, height)
    return transform, height, width


def reproject_cog_to_grid(
    href: str,
    dst_transform: rasterio.Affine,
    height: int,
    width: int,
    resampling: Resampling = Resampling.bilinear,
    sign: bool = True,
) -> np.ndarray:
    url = sign_pc_href(href) if sign else href
    dst = np.full((height, width), np.nan, dtype=np.float32)
    with rasterio.open(url) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=TARGET_CRS,
            resampling=resampling,
        )
    return dst


def compute_mndwi(green: np.ndarray, swir1: np.ndarray) -> np.ndarray:
    denom = green + swir1
    return np.where(np.abs(denom) > 1e-6, (green - swir1) / denom, 0.0).astype(np.float32)


def compute_slope_deg(dem: np.ndarray, res_m: float = TARGET_RES_M) -> np.ndarray:
    gy, gx = np.gradient(np.nan_to_num(dem, nan=0.0), res_m, res_m)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)


def fetch_volta_cube(out_npz: Path) -> Path:
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    dst_transform, height, width = build_target_grid()

    pre_s1 = get_stac_item("sentinel-1-rtc", PRE_S1_ID)
    post_s1 = get_stac_item("sentinel-1-rtc", POST_S1_ID)
    post_s2_t30 = get_stac_item("sentinel-2-l2a", POST_S2_T30_ID)
    post_s2_t31 = get_stac_item("sentinel-2-l2a", POST_S2_T31_ID)

    def to_db(arr: np.ndarray) -> np.ndarray:
        return (10.0 * np.log10(np.clip(arr, 1e-5, None))).astype(np.float32)

    def mosaic_s2_band(asset_key: str, resampling: Resampling = Resampling.bilinear) -> np.ndarray:
        a = reproject_cog_to_grid(post_s2_t30["assets"][asset_key]["href"], dst_transform, height, width, resampling=resampling)
        b = reproject_cog_to_grid(post_s2_t31["assets"][asset_key]["href"], dst_transform, height, width, resampling=resampling)
        return np.where(np.isfinite(a) & (a > 0), a, b).astype(np.float32)

    pre_vv = to_db(reproject_cog_to_grid(pre_s1["assets"]["vv"]["href"], dst_transform, height, width))
    pre_vh = to_db(reproject_cog_to_grid(pre_s1["assets"]["vh"]["href"], dst_transform, height, width))
    post_vv = to_db(reproject_cog_to_grid(post_s1["assets"]["vv"]["href"], dst_transform, height, width))
    post_vh = to_db(reproject_cog_to_grid(post_s1["assets"]["vh"]["href"], dst_transform, height, width))

    s2_b03 = mosaic_s2_band("B03")
    s2_b08 = mosaic_s2_band("B08")
    s2_b11 = mosaic_s2_band("B11")
    s2_scl = mosaic_s2_band("SCL", resampling=Resampling.nearest)

    # Copernicus GLO-30 DEM tiles covering 5.95-6.20 N, 0.45-0.70 E (N05_E000 and N06_E000)
    dem_n05 = reproject_cog_to_grid(
        "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N05_00_E000_00_DEM/Copernicus_DSM_COG_10_N05_00_E000_00_DEM.tif",
        dst_transform,
        height,
        width,
        sign=False,
    )
    dem_n06 = reproject_cog_to_grid(
        "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N06_00_E000_00_DEM/Copernicus_DSM_COG_10_N06_00_E000_00_DEM.tif",
        dst_transform,
        height,
        width,
        sign=False,
    )
    dem = np.where(np.isfinite(dem_n06), dem_n06, dem_n05).astype(np.float32)
    slope = compute_slope_deg(dem, TARGET_RES_M)

    mndwi = compute_mndwi(s2_b03, s2_b11)
    ndwi = compute_mndwi(s2_b03, s2_b08)
    # Valid clear-sky pixels: SCL in {4 (veg), 5 (bare), 6 (water), 7 (unclassified)} and finite SAR/DEM
    clear_mask = np.isin(s2_scl.astype(np.int32), [4, 5, 6, 7]) & np.isfinite(pre_vv) & np.isfinite(post_vv) & np.isfinite(dem)
    water_label = ((mndwi > 0.0) | (s2_scl.astype(np.int32) == 6)).astype(np.uint8)

    np.savez_compressed(
        out_npz,
        pre_vv=pre_vv,
        pre_vh=pre_vh,
        post_vv=post_vv,
        post_vh=post_vh,
        delta_vv=(post_vv - pre_vv).astype(np.float32),
        delta_vh=(post_vh - pre_vh).astype(np.float32),
        dem=dem,
        slope=slope,
        mndwi=mndwi,
        ndwi=ndwi,
        clear_mask=clear_mask.astype(np.uint8),
        water_label=water_label,
        transform=np.array(list(dst_transform)[:6], dtype=np.float64),
    )
    return out_npz
