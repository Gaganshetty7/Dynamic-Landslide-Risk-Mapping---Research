# PROJECT_GUIDE.md

## Project Overview

This project implements a **dynamic landslide risk mapping and validation framework** by integrating
static susceptibility information with **time-varying rainfall triggers** and historical landslide
inventories. The objective is to evaluate how dynamic rainfall-driven risk maps improve landslide
prediction and validation performance compared to static models.

**Research goals:**
- Generate daily/event-based dynamic landslide risk maps.
- Integrate rainfall intensity and antecedent rainfall conditions.
- Validate predictions using NASA Global Landslide Catalog and India-specific events.
- Compare static vs dynamic risk performance across multiple years.

**High-level methodology:**
1. Ingest rainfall data (NetCDF) and static susceptibility rasters.
2. Compute rainfall-derived metrics (24h, 72h).
3. Generate dynamic risk maps as GeoTIFFs.
4. Validate against landslide inventories using ROC and statistical metrics.
5. Aggregate and compare results temporally and spatially.

---

## Folder Structure Explanation

### Root-level files
- `dynamic_risk_mapping_landslides.py` – Core script for generating dynamic risk maps.
- `validate_risk_nasa.py` – Validation logic using NASA landslide catalog.
- `run_entire_workflow.ipynb` – End-to-end execution notebook.
- `aggregate_performance.ipynb`, `summary_script.ipynb` – Performance aggregation and reporting.
- `compare_static_dynamic.ipynb` – Comparative analysis notebook.
- `README.md` – High-level project description.

### `data/` **(partially untracked)**
- `nasa_global_landslide_catalog_point.csv` – Landslide inventory (tracked; lightweight).
- `ILSM (GeoTIFF) data files/` – Static susceptibility rasters (**not tracked**).
- `Rainfall_Data _dailyhourly_from_IMD_0.25_grid/` – IMD rainfall NetCDF files (**not tracked**).

### `india specific events/`
- Extracted India-only landslide event CSVs by year.
- Used for regional validation and comparison.

### `all_outputs/` **(not tracked)**
- Event-wise dynamic risk GeoTIFFs.
- Resampled rainfall rasters.
- Validation CSVs, ROC plots, summaries.
- Organized by year and event date.
- Fully reproducible from scripts.

### `outputs/` **(not tracked)**
- Temporary and final raster outputs for specific runs.
- Validation artifacts for selected case studies.

### `performance_analysis/` **(not tracked)**
- Aggregated plots, CSV metrics, and performance reports.

### `static_comparison/` **(not tracked)**
- Static vs dynamic comparison figures and reports.

### `QGIS Output/` and `QGIS qml file/`
- QGIS project files, styling (`.qml`) and visualization outputs.
- Only `.qml` is tracked; generated QGIS outputs are excluded.

---

## 📦 Data & Resources (CRITICAL)

### 1. IMD Rainfall Data (0.25° Grid)
- **Type:** Daily/hourly rainfall (NetCDF)
- **Source:** India Meteorological Department (IMD)
- **Access:** IMD data portal (registration required)
- **Expected path:**


### Conda Environment

A reproducible Conda environment specification is provided.

Create the environment using:

```bash
conda env create -f environment.yml
conda activate landslide
