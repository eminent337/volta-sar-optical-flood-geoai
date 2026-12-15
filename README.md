# Volta SAR + Optical Flood GeoAI (2023 Akosombo Dam Spillage)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminent337/volta-sar-optical-flood-geoai/blob/main/notebooks/01_volta_flood_geoai_colab.ipynb)

**Author:** Peter Aryee ([paryee.geospatial@gmail.com](mailto:paryee.geospatial@gmail.com) | [LinkedIn](https://linkedin.com/in/paryee-geospatial))  
**Focus:** Real-Data Multi-Modal Earth Observation (Sentinel-1 SAR + Sentinel-2 Optical + Copernicus GLO-30 DEM) & PyTorch U-Net Semantic Segmentation

---

## Data & Reproducibility (100% Real Public Data — Zero Synthetic Data)
Every input layer is fetched live and co-registered onto a common **30 m UTM Zone 31N (`EPSG:32631`)** grid over the **Lower Volta River Basin (Mepe–Sogakope, Ghana: `0.45°E–0.70°E, 5.95°N–6.20°N`)**:

- **Pre-Flood Sentinel-1A RTC (2023-08-24, Ascending):** `S1A_IW_GRDH_1SDV_20230824T181022_20230824T181047_050021_0604A6_rtc` (VV, VH backscatter)
- **Peak-Flood Sentinel-1A RTC (2023-10-23, Ascending):** `S1A_IW_GRDH_1SDV_20231023T181023_20231023T181048_050896_06228D_rtc` (VV, VH backscatter)
- **Independent Optical Validation (2023-10-30, 19.5% cloud):** `S2A_MSIL2A_20231030T101141_R022_T30NZM_20241108T000202` (B03, B08, B11, SCL -> MNDWI/NDWI clear-sky water labels)
- **Elevation & Slope:** AWS Open Data **Copernicus GLO-30 30 m DEM** (`N05_00_E000_00` & `N06_00_E000_00`)

## Methodology
1. **8-Channel Feature Cube:** `[pre_VV, pre_VH, post_VV, post_VH, delta_VV, delta_VH, elevation_m, slope_deg]`.
2. **Leakage-Free Spatial Block Split:** North 60% of the basin for training; South 40% held out for spatial generalization evaluation.
3. **Model:** 4-level PyTorch `UNetFloodSeg` trained with masked BCE + Dice loss on **Google Colab Tesla T4 GPU**.

## Spatial Holdout Benchmark (Colab Tesla T4, South 40% Unseen Basin)

| Model | IoU | F1 | Precision | Recall | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SAR Threshold (`VV < -16 dB`)** | **0.8181** | **0.9000** | **0.9324** | 0.8697 | **0.9941** |
| **PyTorch U-Net (8-ch SAR + DEM, CUDA)** | 0.5697 | 0.7258 | 0.5814 | **0.9657** | 0.9776 |
| HistGradientBoosting (Tabular SAR + DEM) | 0.1507 | 0.2619 | 0.1516 | 0.9622 | 0.8332 |

- **GPU Run:** `Tesla T4` (`73.82 s` for 50 epochs across 300 real `128×128` patches)
- **Estimated Flooded Extent (U-Net):** `41.76 km²` across the `926×927` (`30 m`) Lower Volta grid
- **Interactive Map:** `output/volta_flood_map.html`

## Quickstart
```bash
PYTHONPATH=src pytest -q
python3 scripts/run_volta_pipeline.py --device cuda --epochs 25
```
