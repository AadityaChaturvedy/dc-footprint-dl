# `dc-footprint-dl`

**Multi-Source Deep Learning and Counterfactual Thermal Modelling of Indian Data Centres**

Aaditya Chaturvedy, Arnav Bharadwaj, G Bhargavi  
Department of Computing Technologies, SRM Institute of Science and Technology, Kattankulathur, Tamil Nadu, 603203, India

**Status:** Manuscript under peer review (2026).

This repository contains the footprint-verified Indian data centre inventory, Google Earth Engine (GEE) cube exporters, PyTorch and LightGBM training pipelines, conformal thermal attribution and staggered difference-in-differences evaluation code, and the full provenance registry ([`REFERENCES.md`](REFERENCES.md)).

---

## Key Findings

- **Inventory (`inventory/`):** 70 footprint-verified Indian data centres across 8 metro clusters and one Tier-2/Other cluster (67 Google Open Buildings v3 polygons + 3 buffer fallbacks; 38 with documented IT load totalling `504.7 MW`, median `6.7 MW`, range `0.2–60.0 MW`), paired with 344 large-roof warehouse hard negatives (`2,000–100,000 m²`, `≥ 2 km` from any data centre) and 64 LCZ- and height-matched urban controls.

### Module A — Counterfactual LST & Thermal Attribution (`Grid-30`, `n = 4,408` non-DC chips)

Data centre chips and 2 km buffers around every facility are excluded from both training and validation.

| Config | Model | Validation Protocol | RMSE (°C) | MAE (°C) | R² | 90% Coverage |
|---|---|---|---:|---:|---:|---:|
| `A_lgbm` | LightGBM (per-pixel) | Random 80/20 (`881` chips) | 1.543 | 1.206 | 0.738 | — |
| `A_smoke` | Scratch FiLM U-Net | Random 80/20 (`881` chips) | 1.100 | 0.842 | 0.867 | 90.9% |
| `A_unet_spatial` | ResNet-50 FiLM U-Net + `anchor_t2m` | 5-fold 8 km spatial blocks | **1.011** | **0.773** | **0.886** | **87.6%** |
| `A_unet_lomo` | ResNet-50 FiLM U-Net | 9-fold LOMO (zero-shot) | 1.943 | 1.620 | 0.081 | 68.6% |
| `A_prithvi_lora` | Prithvi-EO-2.0 300M + rank-8 LoRA (3.2M/307M trainable) | 9-fold LOMO (zero-shot) | **1.752** | **1.463** | **0.272** | 61.3% |

- Under zero-shot leave-one-metro-out (LOMO) evaluation, Prithvi-EO-2.0 with LoRA achieves lower RMSE than ResNet-50 in **7 of 9** held-out metros (mean improvement `−0.191 °C`).
- Under the 5-fold spatial-block ensemble, the median midday observed-minus-counterfactual LST residual at Indian data centres is **`−0.114 °C`** (mean `−0.153 °C`), indistinguishable from matched urban controls (`−0.168 °C`, Mann–Whitney `p = 0.718`, Welch `p = 0.838`) and cooler than large-roof warehouses (`+0.413 °C`, Mann–Whitney `p = 5.1 × 10⁻⁴`, Welch `p = 9.5 × 10⁻⁵`).
- **`0 / 70`** data centres pass Benjamini–Hochberg FDR control (`q ≤ 0.05`). Background calibration (`n = 461`) yields mean `+0.043 °C`, median `+0.009 °C`, SD `0.663 °C`, and 90% conformal half-width `1.060 °C` (`87.5%` empirical coverage on matched controls).
- No dose-response relationship with IT load (`n = 38`; Pearson `r = −0.167, p = 0.315`; Spearman `ρ = −0.235, p = 0.156`). Median roof surface flux ratio `Q_obs / Q_dc` is `0.000` (range `−0.204` to `+0.222` at `PUE = 1.5`, rounded from Uptime Institute's 2024 global survey average of 1.56).
- Synthetic Gaussian plume injections reach 80% detection power (`α = 0.05`) at peak amplitudes of **`2.4`, `2.1`, and `1.9 °C`** for `100`, `250`, and `500 m` plume radii, respectively.

### Module B — 10 m Hard-Negative Detection (`Grid-10`, `n = 894` chips, `7.83%` DC)

Evaluated on a population-stratified random 80/20 split (top 0.1% pixel logit pooling for chip scoring).

- `B_detector_resnet50` (ImageNet ResNet-50, 26 channels): chip AUROC **`0.866`**, AP **`0.513`** (`6.6×` random AP `0.078`).
- `B_detector_prithvi` (SSL4EO-S12 MoCo ResNet-50 + 64-d AlphaEarth embeddings, 90 channels; uses SSL4EO-S12 ResNet-50 rather than Prithvi): chip AUROC **`0.893`** (peak `0.939` at epoch 11), AP **`0.569`** (`7.3×` random). Raw `argmax` pixel IoU stays at `0.000–0.001` under ~10,000:1 pixel imbalance; operational pixel maps require probability thresholding tuned on a validation PR curve.

### Module C — Longitudinal Footprint (2019–2024, `250 m` / `19.63 ha` cores)

- Baseline 2019 cores averaged `10.97 ha` built area (`56%`) and `1.18 ha` tree cover (`6%`).
- Gardner (2022) two-stage staggered difference-in-differences (`did2s`, `n = 29` identified sites, `174` site-years) finds no statistically significant change at commissioning for built area, trees, NDVI, NDMI, or VIIRS night-time radiance (pre-trends rejected for built area `p = 0.029`, trees `p = 0.021`, and NDMI `p = 0.026`; not rejected for NDVI `p = 0.114` and VIIRS `p = 0.968`).
- Fleet mean VIIRS night-time radiance rose **`+32.5%`** (`36.49 → 48.36 nW cm⁻² sr⁻¹`; `69 / 70` positive Theil–Sen slopes, median `+2.527 / yr`), reflecting corridor-wide growth unrelated to commissioning.
- Exploratory 5 km cluster Sentinel-5P tropospheric NO₂ (2023–2024) spans `52.2 µmol m⁻²` (Chennai) to `169.3 µmol m⁻²` (Delhi NCR, `3.2×` Chennai); at ~5.5 km resolution it is not attributed to individual facilities.

---

## Repository Structure

```text
dc-footprint-dl/
├── configs/
│   ├── A_lgbm.yaml              # LightGBM tabular baseline (Grid-30)
│   ├── A_smoke.yaml             # Scratch FiLM U-Net smoke config
│   ├── A_unet_spatial.yaml      # Primary ResNet-50 FiLM U-Net (5-fold 8 km spatial blocks)
│   ├── A_unet_lomo.yaml         # ResNet-50 FiLM U-Net (9-fold LOMO)
│   ├── A_prithvi_lora.yaml      # Prithvi-EO-2.0 300M + rank-8 LoRA (9-fold LOMO)
│   ├── B_detector_resnet50.yaml # 26-ch ImageNet ResNet-50 detector (Grid-10)
│   ├── B_detector_prithvi.yaml  # 90-ch SSL4EO-S12 MoCo ResNet-50 + AlphaEarth (note name)
│   └── C_change_siamese.yaml    # Modular Siamese change-net config (not used for did2s results)
├── inventory/
│   ├── curated_india_dcs.csv    # 42 curated hyperscale/colocation records with source URLs
│   ├── seed_peeringdb_india.json
│   ├── dc_india.geojson         # 70 verified data centre footprints
│   ├── hard_negatives_india.geojson # 344 warehouse roofs
│   ├── controls_india.geojson   # 64 matched urban controls
│   ├── substations_india.geojson # Empty extension (0 rows; Overpass API blocked)
│   └── qa_report.json
├── notebooks/
│   └── colab.ipynb              # Full-scale Colab Pro (A100/L4) + Google Drive workflow
├── src/dcfp/
│   ├── inventory.py             # Inventory assembly, Open Buildings enrichment, QA
│   ├── gee.py                   # Earth Engine helpers and scaling constants
│   ├── cube.py                  # Resumable GEE computePixels exporter (Grid-30 & Grid-10)
│   ├── sampling.py              # Spatial-block & LOMO splitting, stratified sampling
│   ├── data.py                  # Zarr dataset loaders and normalisation statistics
│   ├── models.py                # CounterfactualUNet, Prithvi LoRA, LightGBM, DCDetector, SiameseChangeNet
│   ├── train.py                 # Mixed-precision training loop
│   ├── attribution.py           # Deep ensembles, split-conformal p-values, MDE, energy balance
│   ├── footprint.py             # 2019–2024 annual panel & cluster NO₂ extractor
│   ├── causal.py                # Gardner (2022) did2s, Mann–Kendall, Theil–Sen, BH-FDR
│   ├── evaluate.py              # Downstream CLI (thermal & footprint subcommands)
│   ├── figures.py               # Matplotlib figure generators
│   └── ecostress.py             # Optional 70 m night-time ECOSTRESS helper (future follow-up)
├── tests/                       # 19 pytest unit tests
├── REFERENCES.md                # Collection IDs, scaling constants, citations, facility URLs
├── pyproject.toml
├── uv.lock
└── LICENSE                      # MIT License
```

**Unpopulated modular extensions:** `inventory/substations_india.geojson` contains 0 rows because Overpass API requests were blocked during the run, the WRI Aqueduct 4.0 water-stress join requires supplying the external HydroBASINS shapefile, and `src/dcfp/ecostress.py` is included for future night-time 70 m ECOSTRESS follow-up.

---

## Setup & Reproduction

### Local Setup (Python 3.12 + `uv`)

```bash
uv sync --python 3.12
cp .env.example .env  # optional: set EARTHDATA_TOKEN for ECOSTRESS CMR access
uv run pytest -q
```

### 1. Inventory Build & QA

```bash
uv run python -m dcfp.inventory build
# Optional flags: --skip-gee-enrich  --with-osm  --global-osm
```

### 2. Satellite Cube Export (Google Earth Engine)

```bash
# Small local dev cubes
uv run python -m dcfp.cube export --grid grid30 --mode dev --output-dir data/dev_cube
uv run python -m dcfp.cube export --grid grid10 --mode dev --output-dir data/dev_cube

# Full-scale cubes (4,478 Grid-30 chips; 894 Grid-10 chips)
uv run python -m dcfp.cube export --grid grid30 --mode full --workers 4 --output-dir data/full_cube
uv run python -m dcfp.cube export --grid grid10 --mode full --workers 4 --output-dir data/full_cube
```

### 3. Model Training

Local smoke and tabular baseline runs:

```bash
uv run python -m dcfp.train configs/A_smoke.yaml
uv run python -m dcfp.train configs/A_lgbm.yaml
```

For full-scale GPU training, open [`notebooks/colab.ipynb`](notebooks/colab.ipynb) in Google Colab Pro (A100/L4), mount Google Drive, install `pip install -e ".[gfm]"`, and run:

- `configs/A_unet_spatial.yaml`
- `configs/A_unet_lomo.yaml`
- `configs/A_prithvi_lora.yaml`
- `configs/B_detector_resnet50.yaml`
- `configs/B_detector_prithvi.yaml`

(`dcfp.train` accepts `--zarr` and `--output-dir` overrides.)

### 4. Downstream Evaluation

```bash
# Module A: deep ensemble attribution, placebos, MDE curve, and energy balance
uv run python -m dcfp.evaluate thermal \
  --zarr data/full_cube/grid30.zarr \
  --model-dir outputs/A_unet_spatial \
  --output-dir outputs/results/thermal_spatial

# Module C: 2019–2024 GEE footprint panel, did2s event study, and trends
uv run python -m dcfp.evaluate footprint \
  --output-dir outputs/results/footprint \
  --thermal-csv outputs/results/thermal_spatial/dc_thermal_sites.csv
```

Use `--skip-gee` on `footprint` to re-run `did2s` and trend tables from an existing local panel CSV, or `--no-mde` on `thermal` to skip synthetic plume injection.

---

## Data Sources, Provenance & Licenses

See [`REFERENCES.md`](REFERENCES.md) for every Earth Engine collection ID, scaling formula, physical constant, literature citation, and per-facility source URL.

- **Code:** [MIT License](LICENSE), Copyright (c) 2026 Aaditya Chaturvedy, Arnav Bharadwaj, G Bhargavi.
- **USGS/NASA Landsat 8/9 & NASA ECOSTRESS:** Public Domain.
- **ESA/Copernicus Sentinel-1, Sentinel-2, Sentinel-5P & GLO-30 DEM:** Copernicus Open Access.
- **ECMWF ERA5-Land:** Copernicus C3S.
- **Google Open Buildings, Dynamic World & AlphaEarth Foundations:** CC-BY 4.0.
- **ESA WorldCover v200, Global LCZ Map & WRI Aqueduct 4.0:** CC-BY 4.0.
- **PeeringDB:** PeeringDB Data License / CAIDA Archive.
- **OpenStreetMap:** Open Database License (ODbL 1.0).

---

## Citation

```bibtex
@unpublished{chaturvedy2026indiadc,
  author = {Chaturvedy, Aaditya and Bharadwaj, Arnav and Bhargavi, G},
  title  = {Multi-Source Deep Learning and Counterfactual Thermal Modelling of Indian Data Centres},
  year   = {2026},
  note   = {Manuscript under peer review},
  url    = {https://github.com/AadityaChaturvedy/dc-footprint-dl}
}
```
