# References, Datasets, Constants, and Facility Metadata Provenance

All external literature claims, satellite dataset specifications, physical constants, and Indian data centre facility numbers used in `dc-footprint-dl` are logged below. Any value not verified from an authoritative source is left `null` in code/data rather than estimated.

---

## 1. Scientific Literature

| Ref ID | Citation | Key Numerical / Methodological Values Used | Link / Identifier |
|---|---|---|---|
| **LIT-01** | Marinoni, A., Cambria, E., Lin, W., Dalla Mura, M., Chanussot, J., Ragusa, E., Tso, C. Y., Zhu, Y., & Horton, B. (2026). *The data heat island effect: quantifying the impact of AI data centers in a warming world.* | Reports +2 °C average LST increase (up to +9.1 °C) up to ~10 km around global AI data centres affecting ~340M people (MODIS multi-decadal analysis). Motivates our counterfactual separation. | `arXiv:2603.20897` |
| **LIT-02** | Jing, J. (2026). *Satellite observations and energy balance constrain the thermal footprint of a hyperscale data-centre cluster.* *Environmental Research Letters* (Nov 2026). | Finds 1.8–2.2 °C **daytime** cooling around Tokyo hyperscale clusters via high-albedo modern roofs/land conversion, <0.24–0.29 °C nighttime LST shift, and 6–43× energy-balance constraint. | IOP Publishing / ERL (2026) |
| **LIT-03** | Gardner, J. (2022). *Two-stage differences in differences.* (Implemented in `pyfixest.estimation.did2s`). | Two-stage DiD residualization (`did2s`) for staggered commissioning years avoiding TWFE negative-weighting bias. | `arXiv:2207.05943` |
| **LIT-04** | Perez, E., Strub, F., de Vries, H., Dumoulin, V., & Courville, A. (2018). *FiLM: Visual Reasoning with a General Conditioning Layer.* *AAAI 2018*. | Feature-wise Linear Modulation ($\gamma(c)\odot x + \beta(c)$) conditioning U-Net decoder feature maps on overpass meteorology. | `arXiv:1709.07871` |
| **LIT-05** | Kendall, A., & Gal, Y. (2017). *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?* *NeurIPS 2017*. | Heteroscedastic Gaussian aleatoric variance head ($\mu, \log\sigma^2$) combined with model uncertainty. | NeurIPS 2017 |
| **LIT-06** | Seitzer, M., Tavakoli, A., Antic, D., & Martius, G. (2022). *On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks.* *ICLR 2022*. | $\beta$-NLL loss ($\beta=0.5$) preventing variance inflation from dominating early gradient updates. | `arXiv:2203.09168` |
| **LIT-07** | Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.* *NeurIPS 2017*. | 5-seed deep ensemble decomposing predictive variance into aleatoric ($\overline{\sigma^2}$) + epistemic ($\text{Var}(\mu_m)$). | `arXiv:1612.01474` |
| **LIT-08** | Angelopoulos, A. N., & Bates, S. (2023). *Conformal Prediction: A Gentle Introduction.* *Foundations and Trends in Machine Learning*, 16(4). | Distribution-free split-conformal p-values and finite-sample coverage intervals on held-out background residuals. | `arXiv:2107.07511` |
| **LIT-09** | Sundararajan, M., Taly, A., & Yan, Q. (2017). *Axiomatic Attribution for Deep Networks.* *ICML 2017*. | Integrated Gradients (`captum.attr.IntegratedGradients`) for surface/meteorological channel attribution. | ICML 2017 |
| **LIT-10** | Liang, S. (2001). *Narrowband to broadband conversions of land surface albedo I: Algorithms.* *Remote Sensing of Environment*, 76(2), 213–238. | Shortwave broadband albedo coefficients for Landsat/Sentinel-2 surface reflectance bands. | `doi:10.1016/S0034-4257(00)00205-4` |
| **LIT-11** | Sobrino, J. A., Jiménez-Muñoz, J. C., & Paolini, L. (2004). *Land surface temperature retrieval from LANDSAT TM 5.* *Remote Sensing of Environment*, 90(4), 434–440. | Dynamic NDVI-threshold land surface emissivity formulation ($P_v$, $\varepsilon_{\text{soil}}$, $\varepsilon_{\text{veg}}$). | `doi:10.1016/j.rse.2004.02.003` |
| **LIT-12** | Demuzere, M., Kittner, J., Martilli, A., Mills, G., Moede, C., Stewart, I. D., van Vliet, J., & Bechtel, B. (2022). *A global map of local climate zones to support earth system modelling and urban-scale environmental science.* *Earth System Science Data*, 14, 3835–3873. | 100 m global LCZ typology (classes 1–10 built, 11–17 natural) for matched controls and stratified sampling. | `doi:10.5194/essd-14-3835-2022` |
| **LIT-13** | Szwarcman, D., et al. (2024). *Prithvi-EO-2.0: A Versatile Multi-Temporal Foundation Model for Earth Observation Applications.* | Multi-temporal HLS 3D-ViT backbone (300M/600M) fine-tuned via TerraTorch + LoRA on Colab Pro. | `arXiv:2412.02732` |
| **LIT-14** | Wang, Y., Braham, N. A. A., Xiong, Z., Liu, C., Albrecht, C. M., & Zhu, X. X. (2023). *SSL4EO-S12: A Large-Scale Multi-Modal, Multi-Temporal Dataset for Self-Supervised Learning in Earth Observation.* *IEEE GRSM*, 11(3), 98–106. | Self-supervised MoCo-v2 ResNet-50 pretrained weights on Sentinel-1/2 (`torchgeo`). | `arXiv:2211.07044` |
| **LIT-15** | Brown, C. F., et al. (2025). *AlphaEarth Foundations: An embedding field model for accurate and efficient global mapping from sparse label data.* | 64-dimensional 10 m annual multi-sensor embedding vectors (`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`). | `arXiv:2507.22291` |
| **LIT-16** | Uptime Institute (2024, 2025). *Annual Global Data Center Survey.* | Global average Power Usage Effectiveness (PUE): 1.56 (2024), 1.54 (2025); motivates our baseline `PUE = 1.5` with sensitivity `[1.2, 1.8]`. | https://uptimeinstitute.com/ |

---

## 2. Satellite, Meteorological & Geospatial Datasets

| Dataset | Platform / Collection ID | Spatial Res. | Key Bands / Variables Used | Scale / QA / Notes | License / URL |
|---|---|---|---|---|---|
| **Landsat 8/9 C2 L2** | GEE `LANDSAT/LC08/C02/T1_L2`, `LANDSAT/LC09/C02/T1_L2` | 30 m (TIR native 100 m resampled to 30 m) | `ST_B10`, `SR_B2..SR_B7`, `QA_PIXEL` | `ST_B10*0.00341802+149.0-273.15` °C; `SR*2.75e-5-0.2`; QA `bitwiseAnd(0xBF)==0` | Public Domain (`doi:10.5066/P9OGBGM6`) |
| **ECOSTRESS L2T LSTE v002** | NASA CMR `ECO_L2T_LSTE` (`002`) | 70 m | `LST.tif`, `QC.tif`, `cloud.tif` | Nighttime Indian overpasses (IST 20:00–05:00); Kelvin (`LST - 273.15`) | Public Domain (https://cmr.earthdata.nasa.gov/search/granules.json) |
| **Sentinel-2 L2A Harmonized** | GEE `COPERNICUS/S2_SR_HARMONIZED` | 10 m / 20 m | `B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12`, `SCL` | `SR*0.0001`; clear land `SCL in {4,5,7}` | Copernicus Open Access |
| **Sentinel-1 GRD** | GEE `COPERNICUS/S1_GRD` | 10 m | `VV`, `VH` (IW, dB) | Monsoon-robust SAR backscatter | Copernicus Open Access |
| **AlphaEarth Embeddings** | GEE `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` | 10 m | `A00`..`A63` (64 dims) | Annual multi-sensor embedding field | CC-BY 4.0 |
| **Dynamic World V1** | GEE `GOOGLE/DYNAMICWORLD/V1` | 10 m | 9 LULC class probabilities (`water..bare`) | Annual/composited class probabilities | CC-BY 4.0 |
| **Open Buildings 2.5D Temporal** | GEE `GOOGLE/Research/open-buildings-temporal/v1` | ~4 m (sampled 10/30 m) | `building_presence`, `building_height`, `building_fractional_count` | Annual 2016–2023 building height & presence | CC-BY 4.0 |
| **Open Buildings v3 Polygons** | GEE `GOOGLE/Research/open-buildings/v3/polygons` | Vector | `confidence`, `area_in_meters` | Filtered `confidence >= 0.65`; also supplies large-roof hard-negative parcels (`2,000–100,000 m²`, `confidence >= 0.70`) | CC-BY 4.0 |
| **ERA5-Land Hourly** | GEE `ECMWF/ERA5_LAND/HOURLY` | ~11.1 km | `temperature_2m`, `dewpoint_temperature_2m`, `surface_solar_radiation_downwards_hourly`, `u_component_of_wind_10m`, `v_component_of_wind_10m` | ±1 h Landsat overpass window; solar `J/m^2/hr / 3600 = W/m^2` | Copernicus C3S (`doi:10.24381/cds.e2161bac`) |
| **MODIS Terra/Aqua LST** | GEE `MODIS/061/MOD11A1`, `MODIS/061/MYD11A1` | 1 km | `LST_Day_1km`, `LST_Night_1km`, `QC_Day`, `QC_Night` | `DN * 0.02 - 273.15` °C; `QC & 3 == 0` | Public Domain |
| **VIIRS Day/Night LST** | GEE `NASA/VIIRS/002/VNP21A1D`, `VNP21A1N` | 1 km | `LST_1KM`, `QC` | Already Kelvin (`LST_1KM - 273.15`); `QC & 3 == 0` and cloud bits `== 0` | Public Domain |
| **VIIRS DNB Monthly NTL** | GEE `NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG` | ~463 m (500 m) | `avg_rad`, `cf_cvg` | Stray-light corrected monthly radiance ($\text{nW cm}^{-2}\text{sr}^{-1}$) | Public Domain |
| **Sentinel-5P NO₂ OFFL** | GEE `COPERNICUS/S5P/OFFL/L3_NO2` | ~5.5 km | `tropospheric_NO2_column_number_density` | Cluster-level exploratory analysis only ($\text{mol m}^{-2}$) | Copernicus Open Access |
| **Copernicus DEM GLO-30** | GEE `COPERNICUS/DEM/GLO30_2024_1` | 30 m | `DEM` | Elevation (m) for ±30 m terrain matching & U-Net input | Copernicus Open Access |
| **ESA WorldCover v200** | GEE `ESA/WorldCover/v200` | 10 m | `Map` (`10=trees, 50=built, 60=bare, 80=water`) | Static land cover & stratification | CC-BY 4.0 |
| **JRC Global Surface Water** | GEE `JRC/GSW1_4/GlobalSurfaceWater` | 30 m | `occurrence` | Water mask (`occurrence >= 10%`) | Copernicus / JRC Open |
| **Global LCZ Map** | GEE `RUB/RUBCLIM/LCZ/global_lcz_map/latest` | 100 m | `LCZ_Filter`, `LCZ_Probability` | Stratification & control matching | CC-BY 4.0 |
| **WRI Aqueduct 4.0** | WRI Data Explorer (`aqueduct-4-0-current-future-global-maps-data`) | HydroBASINS L6 | `bws_raw`, `bws_cat`, `bws_label` | Basin-scale baseline water-stress exposure join | CC-BY 4.0 (https://data.wri.org/dataset/aqueduct-4-0-current-future-global-maps-data) |
| **PeeringDB / CAIDA** | `https://www.peeringdb.com/api/fac?country=IN` | Point | `id`, `name`, `city`, `latitude`, `longitude`, `net_count`, `created` | Seed inventory (64 sites from UROP cohort) | PeeringDB Data License |
| **OpenStreetMap Overpass** | `https://overpass-api.de/api/interpreter` | Vector | `telecom=data_center`, `building=data_center|data_centre|warehouse|industrial`, `power=substation` | DC footprints, hard negatives, substations | ODbL 1.0 |

---

## 3. Physical Constants & Algorithmic Formulas

| Quantity / Formula | Exact Constant(s) Used | Source |
|---|---|---|
| **Landsat C2 ST_B10 Kelvin** | `T_K = DN * 0.00341802 + 149.0`, `T_C = T_K - 273.15` | USGS Landsat Collection 2 Level-2 Product Guide |
| **Landsat C2 SR Scale** | `SR = clamp(DN * 0.0000275 - 0.2, 0.0, 1.0)` | USGS Landsat Collection 2 Level-2 Product Guide |
| **Landsat QA_PIXEL Clear Mask** | `(QA_PIXEL & 0xBF) == 0` (excludes fill b0, dilated cloud b1, cirrus b2, cloud b3, shadow b4, snow b5, water b7; ignores bit 6) | USGS Landsat C2 QA_PIXEL bitmask |
| **Broadband Albedo (Liang)** | `0.356*B_blue + 0.130*B_red + 0.373*B_nir + 0.085*B_swir1 + 0.072*B_swir2 - 0.0018` | **LIT-10** (Liang, 2001) |
| **NDVI Dynamic Emissivity** | `Pv = clamp((NDVI - 0.2)/0.3, 0, 1)^2`; `eps = 0.986 + 0.004*Pv` (`0.2<=NDVI<=0.5`), `0.979 - 0.035*Red` (`NDVI<0.2`), `0.990` (`NDVI>0.5`) | **LIT-11** (Sobrino et al., 2004) |
| **Planck Radiative Sensitivity** | `c2 = 0.014388 m*K`, `lambda = 10.9e-6 m` | CODATA / Landsat TIRS Band 10 effective wavelength |
| **Tetens Saturation VPD (kPa)** | `es(T) = 0.61078 * exp(17.27 * T / (T + 237.3))`, `VPD = max(0, es(T2m) - es(Td2m))` | Tetens (1930) / FAO-56 |
| **Stefan–Boltzmann Constant** | `sigma = 5.670374419e-8 W m^-2 K^-4` (linearized radiative coupling `4 * eps * sigma * T_a^3` with `eps = 0.95`) | CODATA 2018 |
| **Bulk Convective Transfer** | `h_c in [10.0, 25.0] W m^-2 K^-1` (`Q_H_equiv = (h_c + 4*eps*sigma*T_a^3) * dT * A`) | **LIT-02** / standard urban surface energy balance |
| **Baseline Data Centre PUE** | `PUE = 1.5` (sensitivity `[1.2, 1.8]`); total heat rejected `Q_dc = PUE * IT_load_MW` | **LIT-16** (Uptime Institute 2024: 1.56; 2025: 1.54) |
| **IMD Seasons** | DJF (12,1,2) Winter; MAM (3,4,5) Pre-Monsoon; JJAS (6,7,8,9) Monsoon; ON (10,11) Post-Monsoon | India Meteorological Department (IMD) |

---

## 4. Curated Indian Data Centre Facilities (`inventory/curated_india_dcs.csv`)

Accessed **2026-12-12**. All `null`/blank values in `curated_india_dcs.csv` represent attributes not publicly disclosed in retrieved sources.

| Ref ID | Facility | Operator | City | Comm. Year | IT Load (MW) | Campus Plan (MW) | Source URL |
|---|---|---|---|---|---|---|---|
| **DC-01** | Equinix MB1 (GPX Mumbai 1) | Equinix | Mumbai | 2012 | 1.5 | — | https://www.datacentermap.com/india/mumbai/equinix-mb1/ |
| **DC-02** | Equinix MB2 (GPX Mumbai 2) | Equinix | Mumbai | 2021 | 24.0 | — | https://dcatlas.io/ |
| **DC-03** | Equinix MB3 | Equinix | Mumbai | 2024 | — | — | https://www.equinix.com/data-centers/asia-pacific-colocation/india-colocation/mumbai-data-centers/mb3 |
| **DC-04** | Equinix MB4 | Equinix | Mumbai | 2023 | — | — | https://www.equinix.com/data-centers/asia-pacific-colocation/india-colocation/mumbai-data-centers/mb4 |
| **DC-05** | Yotta NM1 | Yotta | Panvel | 2020 | 52.0 | 1000.0 | https://yotta.com/data-center/panvel-mumbai-data-center/ |
| **DC-06** | Yotta D1 | Yotta | Greater Noida | 2022 | 30.0 | 160.0 | https://yotta.com/data-center/greater-noida-data-center/ |
| **DC-07** | CtrlS Hyderabad DC1 | CtrlS | Hyderabad | 2009 | 6.0 | — | https://www.ctrls.in/ |
| **DC-08** | CtrlS Hyderabad DC2 | CtrlS | Hyderabad | 2020 | 7.4 | — | https://www.ctrls.in/ |
| **DC-09** | CtrlS Noida DC1 | CtrlS | Noida | — | 8.0 | — | https://www.ctrls.in/noida-datacenter/ |
| **DC-10** | CtrlS Chennai DC2 (Ambattur) | CtrlS | Chennai | 2024 | 27.0 | 72.0 | https://www.ctrls.in/chennai-datacenter/ |
| **DC-11** | CtrlS Kolkata DC1 | CtrlS | Kolkata | 2025 | 16.0 | 60.0 | https://www.ctrls.in/kolkata-datacenter/ |
| **DC-12** | CtrlS Patna DC1 | CtrlS | Patna | 2022 | 0.5 | — | https://www.ctrls.in/ |
| **DC-13** | CtrlS Lucknow DC1 | CtrlS | Lucknow | 2022 | 0.2 | — | https://www.ctrls.in/ |
| **DC-14** | CtrlS Mumbai DC1 | CtrlS | Navi Mumbai | — | — | 700.0 | https://www.ctrls.in/mumbai-datacenter/ |
| **DC-15** | Sify Airoli DC Mumbai | Sify | Navi Mumbai | — | 5.4 | — | https://www.sifytechnologies.com/data-center/ |
| **DC-16** | Sify Tidel DC Chennai | Sify | Chennai | 2001 | 3.6 | — | https://www.sifytechnologies.com/data-center/ |
| **DC-17** | Sify DLF Kolkata | Sify | Kolkata | 2019 | 2.2 | — | https://www.sifytechnologies.com/data-center/ |
| **DC-18** | Sify Infinit Spaces Lucknow | Sify | Lucknow | 2025 | 4.8 | — | https://www.sifytechnologies.com/data-center/ |
| **DC-19** | NTT NAV01 Mahape | NTT | Navi Mumbai | 2022 | 30.0 | 150.0 | https://services.global.ntt/en-us/services-and-products/global-data-centers |
| **DC-20** | NTT Noida DC2A | NTT | Greater Noida | 2024 | 22.4 | 52.8 | https://services.global.ntt/en-us/services-and-products/global-data-centers |
| **DC-21** | Netmagic Vikhroli | NTT / Netmagic | Mumbai | — | 2.4 | — | https://services.global.ntt/ |
| **DC-22** | Netmagic Bangalore DC02 | NTT / Netmagic | Bengaluru | 2014 | 10.0 | — | https://services.global.ntt/ |
| **DC-23** | Netmagic Bangalore DC03 | NTT / Netmagic | Bengaluru | 2018 | 12.0 | — | https://services.global.ntt/ |
| **DC-24** | Netmagic Chennai | NTT / Netmagic | Chennai | — | 2.0 | — | https://www.datacentermap.com/ |
| **DC-25** | STTGDC CHN1 | STT GDC | Chennai | 2005 | 2.5 | — | https://www.sttelemediagdc.com/in-en/data-centres/chennai |
| **DC-26** | STTGDC CHN2 | STT GDC | Chennai | — | 25.5 | — | https://www.sttelemediagdc.com/in-en/data-centres/chennai |
| **DC-27** | STTGDC KOL1 | STT GDC | Kolkata | — | 2.5 | — | https://www.sttelemediagdc.com/in-en/data-centres/kolkata |
| **DC-28** | STTGDC DEL2 | STT GDC | Delhi | — | 1.0 | — | https://www.sttelemediagdc.com/in-en/data-centres/delhi |
| **DC-29** | STTGDC PNQ1 | STT GDC | Pune | 2009 | 9.0 | 40.0 | https://www.sttelemediagdc.com/in-en/data-centres/pune |
| **DC-30** | Bharti Airtel Santhome (CHN1) | Nxtra | Chennai | — | 2.0 | — | https://www.nxtra.in/ |
| **DC-31** | Nxtra Manesar DC1 (NCR 3) | Nxtra | Gurugram | — | 12.5 | — | https://www.nxtra.in/ |
| **DC-32** | Nxtra Bangalore DC1 | Nxtra | Bengaluru | — | 5.4 | — | https://www.nxtra.in/ |
| **DC-33** | Web Werks Mumbai 1 | Web Werks / IMDC | Navi Mumbai | — | 2.3 | 4.0 | https://www.webwerks.in/ |
| **DC-34** | Web Werks Pune 1 | Web Werks / IMDC | Pune | — | 1.6 | 2.0 | https://www.webwerks.in/ |
| **DC-35** | Web Werks Hyderabad | Web Werks / IMDC | Hyderabad | 2023 | 5.5 | — | https://www.webwerks.in/ |
| **DC-36** | Pi Datacenters Amaravati | Pi Datacenters | Amaravati | 2017 | 60.0 | 100.0 | https://pidatacenters.com/ |
| **DC-37** | ESDS Nashik | ESDS | Nashik | 2005 | 0.5 | — | https://baxtel.com/ |
| **DC-38** | AdaniConneX Chennai 1 | AdaniConneX | Chennai | 2022 | 17.0 | 33.0 | https://www.adaniconnex.com/ |
| **DC-39** | AdaniConneX Noida Sector 62 | AdaniConneX | Noida | 2025 | — | 96.0 | https://www.datacentermap.com/ |
| **DC-40** | Princeton Digital Group MU1 | PDG | Navi Mumbai | 2022 | 48.0 | 150.0 | https://princetondg.com/ |
| **DC-41** | Colt DCS Mumbai Campus | Colt DCS | Navi Mumbai | 2020 | 22.0 | 148.0 | https://www.coltdatacentres.net/ |
| **DC-42** | Digital Connexion MAA10 | Digital Connexion | Chennai | 2024 | 20.0 | 100.0 | https://www.datacenters.com/ |
