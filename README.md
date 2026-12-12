# `dc-footprint-dl`

A Multi-Source Deep Learning Framework for Satellite-Based Assessment of the Environmental Footprint of Data Centres in India.

## Framework Modules

- **Module A — Deep Counterfactual Footprint (`CounterfactualUNet`)**: Weather-conditioned (FiLM) heteroscedastic U-Net trained strictly on non-DC background and hard-negative industrial parcels (2 km DC exclusion mask) to decompose observed Land Surface Temperature (LST) anomalies into **land-conversion** vs. **operational** residuals, validated with deep ensembles, split-conformal p-values, warehouse/control placebos, synthetic plume injection MDE curves, and energy-balance checks.
- **Module B — Data Centre Detection & Mapping (`DCDetector`)**: Multi-modal semantic segmentation (`DC`, `hard-negative industrial`, `other`) over Sentinel-2, Sentinel-1, AlphaEarth 64-d embeddings, Dynamic World, Open Buildings 2.5D, Landsat LST, VIIRS DNB, and substation proximity, evaluated via Leave-One-Metro-Out (LOMO) cross-validation.
- **Module C — Pre/Post-Commissioning Change (`SiameseChangeNet` + `did2s`)**: Annual construction-timing change detection paired with Gardner (2022) two-stage staggered event studies across five footprint dimensions: thermal, vegetation/land cover, night-time light, tropospheric $\text{NO}_2$ (exploratory cluster scale), and surface water/moisture exposure.

## Quickstart (Mac Development)

```bash
uv sync --python 3.12
cp .env.example .env  # add EARTHDATA_TOKEN for ECOSTRESS CMR access

# Build/refresh inventory & QA
uv run python -m dcfp.inventory build

# Export small local dev cube (Grid-30 & Grid-10)
uv run python -m dcfp.cube export --grid grid30 --mode dev --output-dir data/dev_cube
uv run python -m dcfp.cube export --grid grid10 --mode dev --output-dir data/dev_cube

# Run unit tests & smoke training
uv run pytest -q
uv run python -m dcfp.train configs/A_smoke.yaml
```

## Full-Scale Training (Google Colab Pro + Google Drive)

Open `notebooks/colab.ipynb` in Google Colab Pro (A100/L4), mount Google Drive (`/content/drive/MyDrive/dc-footprint-dl`), install `pip install -e ".[gfm]"`, export the full Zarr cubes directly to Drive, and run `configs/A_unet_lomo.yaml`, `configs/A_prithvi_lora.yaml`, `configs/B_detector_resnet50.yaml`, and `configs/C_change_siamese.yaml`.

## Sources & Data Licenses

See [`REFERENCES.md`](REFERENCES.md) for full academic citations, physical constants, Indian data centre capacity provenance, and dataset licenses:
- **OpenStreetMap**: Open Database License (ODbL)
- **Copernicus Sentinel-1 / Sentinel-2 / Sentinel-5P / DEM**: Copernicus Open Access
- **USGS/NASA Landsat 8/9 & NASA ECOSTRESS**: Public Domain
- **Google Open Buildings & AlphaEarth Satellite Embeddings / Dynamic World**: CC-BY 4.0
- **WRI Aqueduct 4.0**: CC-BY 4.0
- **PeeringDB**: PeeringDB Data License / CAIDA Archive
