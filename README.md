# VoxSolaris

Code for the article

> Dong, H., Salola, T., Wandji Nyamsi, W., Lindfors, A.V., Kolehmainen, M. Semi-transparent vegetation in voxel-based shading models for rooftop photovoltaics at a boreal site. *Solar Energy* (2026). https://doi.org/10.1016/j.solener.2026.115499

The code, input data, point clouds, Shadow Attenuation Matrices and results of the article are archived on Zenodo: https://doi.org/10.5281/zenodo.20597589 (version 2 and later hold the code of the article; version 1, June 2026, held the original workflow only).

## Reproducing the published results

Python 3.10 with the packages in `requirements.txt`. The FMI PV model is the wheel in `whl/`; `revision/phase_b/runner.py` extracts it into `revision/_vendor_fmi/` on first use, so no installation is needed. Run from `revision/phase_b/`:

| Script | Output | Content |
|---|---|---|
| `run_paper.py` | `out/paper_results.json`, `out/sams_paper/` | The reported model (entry `P0_paper`), the comparisons and ablation, the sensitivity runs and the breakdowns (30–60 min; resumable) |
| `report_paper.py` | `out/paper_report.md` | Tables of `paper_results.json` |
| `make_figures.py` | `out/figures/` | The article's figures (600 dpi PNG) |
| `make_numbers.py` | `out/numbers.tex` | Every number of the article as a LaTeX macro |
| `paper_checks.py` | `out/paper_checks.json` | Checks quoted in the article (conversion factors, station distance) |
| `regression.py` | prints `REGRESSION PASSED` | With the legacy settings, the runner reproduces the numbers of the first submission |
| `reclass_paper.py`, `footprint_check.py` | `out/lidar/` | Reclassification variants and the building-footprint check (NLS, OSM) |
| `run_phase_b.py` | `out/phase_b_results.json`, `out/sams/` | The earlier as-run settings and their variants |

The reported model (P0): Beer–Lambert attenuation with k_eff = 1/β = 0.481; 16 rays per solar disc; the full hemisphere as a 91 × 360 Shadow Attenuation Matrix; a 200 × 200 m voxel scene; attenuation of the beam, sky-diffuse and ground-reflected components inside the FMI PV model; DC-to-AC factors 0.80 and 0.85 and a −30-minute time shift (site-level calibration); evaluation over 10 clear days and the 153-day full period of 2021.

This repository holds the code, the inverter logs, the FMI observations and the small result files (`revision/phase_b/out/paper_results.json` and the reports). The scripts also need the point clouds, the daily model inputs, the clear-sky minutes and the Shadow Attenuation Matrices: download `VoxSolaris_v2.zip` from the Zenodo record above, which contains this code together with all data and results, and run the scripts there.

## Contents

| Path | Content |
|---|---|
| `revision/phase_b/` | The revised model and the analyses of the article |
| `revision/phase_a/` | Provenance checks of the first submission (reproduction, timing diagnostics) |
| `preprocessing_v3.py` | Point-cloud cropping, filtering and reclassification of building returns |
| `shadow_matrix_simulation_*.py`, `pv_analysis_*.py`, `build_extra_data.py`, notebooks | The original workflow (version 1), used by the revised code |
| `data/pvdata/pv_20.xlsx` … `pv_25.xlsx` | 5-minute inverter energy logs, 2020–2025 |
| `data/pvdata/Kuopio Savilahti …` | FMI radiation and weather observations, 1 April–1 October 2021 |
| `whl/` | The FMI PV model package (`fmi_pv_forecaster`), as used |
| `requirements.txt` | Python packages (tested with Python 3.10) |

The sheet names of `pv_22.xlsx` to `pv_25.xlsx` were standardised to `SolarYYYYDetailed`, as in `pv_20.xlsx` and `pv_21.xlsx`, and the editing metadata was cleared; the values are unchanged.

## Licences and data sources

- Code: GNU General Public License v3 (`LICENSE`). The FMI PV model package in `whl/`: MIT licence (https://github.com/fmidev/fmi-open-pv-forecast-packaged).
- Laser scanning point clouds: contains data from the National Land Survey of Finland Laser Scanning Data, licensed under CC BY 4.0.
- Building footprints in `revision/phase_b/out/lidar/`: contains data from the National Land Survey of Finland Topographic Database 10/2026 (CC BY 4.0), and OpenStreetMap data (© OpenStreetMap contributors, Open Database Licence, https://www.openstreetmap.org/copyright).
- Meteorological observations: Finnish Meteorological Institute open data (CC BY 4.0), https://en.ilmatieteenlaitos.fi/download-observations.

---

## Original README (version 1, June 2026)

Note: the cone casting described below is still part of the code. In the article, sampling the solar disc had no measurable effect at the 2 m voxel resolution.

### VoxSolaris
A Voxel-Based Ray-Casting Framework for Simulating Solar Radiation Attenuation in Complex Environments Using LiDAR Data

## Overview
VoxSolaris is a research-focused, high-performance Python simulation engine designed to accurately model solar radiation and shadow dynamics in complex 3D environments. By converting LiDAR point clouds into a volumetric grid (voxels), it can simulate the path of sunlight through intricate urban and forested landscapes with high physical realism.

The engine employs a cone-casting methodology to account for the sun's angular diameter, producing soft, realistic shadows (penumbra). It supports distinct physical models for different environmental features, treating buildings as opaque objects and modeling vegetation as a porous medium using the Beer-Lambert law with class-specific extinction coefficients.

The final output is a detailed shadow attenuation matrix, a CSV file quantifying the solar transmittance at a specific point for every degree of the sky, making it an ideal input for a wide range of scientific applications.

## FMI PV Forecasting Model
VoxSolaris uses the FMI PV forecasting model as the baseline photovoltaic production model before applying site-specific shadow correction. The analysis modules (`pv_analysis_re.py` and `pv_analysis_b2.py`) import `fmi_pv_forecaster` as `pvfc`, configure it with the project site location, panel tilt, panel azimuth, and nominal system power, then call `pvfc.process_radiation_df(...)` to produce the unshaded FMI base forecast.

The model input is an `extra_data` DataFrame containing irradiance and weather variables such as DNI, DHI, GHI, temperature, wind speed, and albedo. In this project, those inputs are built from FMI radiation and weather CSV data, with optional CAMS irradiance support. VoxSolaris then combines the FMI base forecast with the voxel-derived shadow attenuation matrix to produce a shadow-corrected PV forecast for comparison against measured inverter output.

The FMI PV forecaster is referenced from:
<https://github.com/TimoSalola/fmi_pv_forecaster.git> and 
<https://github.com/fmidev/fmi-open-pv-forecast-packaged/tree/vox_solaris_shading_build>

A packaged wheel for this dependency is also included under `whl/` for local installation.

## Key Features
- Voxel-Based Representation: Accurately models true 3D environments, including vertical facades, overhangs, and complex canopy structures, overcoming the limitations of 2.5D DSM/raster methods.

- Cone-Casting for Realism: Simulates sunlight as a cone of rays, not a single point, to produce physically accurate soft shadows (penumbra).

- Multi-Class Attenuation: Supports distinct attenuation models for different object types:

- Binary Occlusion for opaque objects like buildings.

- Beer-Lambert Law for porous media like vegetation.

- Differentiated Vegetation: Allows for multiple vegetation classes (e.g., low, medium, high) with unique extinction coefficients (k-values) for more nuanced forest canopy modeling.

- High-Resolution Output: Generates a detailed shadow attenuation matrix with 1° resolution in both solar azimuth and altitude.
