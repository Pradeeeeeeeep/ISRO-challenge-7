# TESS Exoplanet Transit Detection Pipeline

> **ISRO Prototype** — Automated detection, classification, and model fitting of exoplanet transit signals from TESS light curves.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TESS](https://img.shields.io/badge/Mission-TESS-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

This pipeline automates the end-to-end workflow for finding exoplanet transit signals in TESS photometric data:

```
TIC Catalog → Fetch LC → Preprocess → TLS/BLS Detection → Feature Extraction
     → ML Classification → batman Transit Fit → Visualisation → Report
```

**Key capabilities:**
- Live download from MAST via `lightkurve` (2-min SPOC cadence)
- Savitzky-Golay detrending + sigma-clip outlier removal
- Transit Least Squares (TLS) primary detector with BLS fallback
- 12-feature diagnostic vector (depth, duration, SNR, odd/even ratio, secondary eclipse, shape ratio, …)
- Ensemble classifier: RandomForest + XGBoost with isotonic probability calibration
- Mandel-Agol transit model fitting via `batman` (MAP + optional MCMC)
- Dark-theme matplotlib plots + interactive Plotly figures
- Streamlit dashboard with single-star and batch modes

---

## Project Structure

```
exoplanet-pipeline/
├── data/
│   ├── tic_catalog.csv         # TIC target catalog (TIC_ID, RA, Dec, Tmag, …)
│   └── training_labels.csv     # Labeled dataset (planet/EB/blend/noise)
├── src/
│   ├── __init__.py
│   ├── ingestion.py            # load_catalog, fetch_light_curve
│   ├── preprocessing.py        # preprocess (SG detrend, normalise)
│   ├── detection.py            # detect_signal, CandidateSignal
│   ├── features.py             # extract_features (12 features)
│   ├── classifier.py           # train_classifier, classify_signal
│   ├── fitting.py              # fit_transit_model (batman + emcee)
│   ├── visualization.py        # visualize_result (matplotlib + plotly)
│   └── pipeline.py             # process_star, run_batch
├── models/
│   └── classifier.joblib       # saved trained classifier
├── outputs/
│   ├── plots/                  # TIC<id>.png per-star plots
│   ├── TIC<id>.json            # per-star result JSON
│   └── summary.csv             # batch summary table
├── app.py                      # Streamlit dashboard
├── train_model.py              # CLI: train the classifier
├── run_pipeline.py             # CLI: process single star or batch
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies

```bash
cd exoplanet-pipeline
pip install -r requirements.txt
```

> **Note**: `batman-package` requires a C compiler. On macOS: `xcode-select --install`.
> `transitleastsquares` may need `numba`: `pip install numba`.

### 2. Train the classifier

```bash
python train_model.py
# or with custom options:
python train_model.py --labels data/training_labels.csv --trees 500 --cv 5
```

### 3. Process a single star (CLI)

```bash
python run_pipeline.py --tic 307210830
# With MCMC fitting:
python run_pipeline.py --tic 307210830 --fit MCMC
```

### 4. Batch run (CLI)

```bash
python run_pipeline.py --batch --catalog data/tic_catalog.csv --n 10
```

### 5. Launch the Streamlit dashboard

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

## Pipeline Steps in Detail

| Step | Function | Description |
|------|----------|-------------|
| 1 | `fetch_light_curve(tic_id)` | Download SPOC 2-min cadence LC from MAST; multi-sector stitch |
| 2 | `preprocess(lc)` | Remove NaNs → σ-clip → Savitzky-Golay detrend → normalise |
| 3 | `detect_signal(lc)` | TLS (primary) → BLS (fallback); returns `CandidateSignal` |
| 4 | `extract_features(lc, candidate)` | 12-feature vector (see table below) |
| 5 | `classify_signal(features, model)` | RF+XGB ensemble → label + probability dict |
| 6 | `fit_transit_model(lc, candidate)` | batman Mandel-Agol MAP fit; optional MCMC |
| 7 | `visualize_result(...)` | 2-panel matplotlib PNG + interactive Plotly figure |
| 8 | `process_star(tic_id)` | Orchestrates steps 1–7; returns structured dict |
| 9 | `run_batch(catalog_csv, n)` | Loops over N stars; writes summary CSV |

---

## Feature Vector

| # | Name | Description |
|---|------|-------------|
| 1 | `period_days` | Orbital period |
| 2 | `duration_hrs` | Transit duration |
| 3 | `depth_ppm` | Transit depth |
| 4 | `snr` | Signal-to-noise ratio |
| 5 | `sde` | Signal Detection Efficiency (TLS) |
| 6 | `odd_even_ratio` | \|odd_depth − even_depth\| / mean_depth |
| 7 | `secondary_depth_ppm` | Depth at phase 0.5 (secondary eclipse) |
| 8 | `shape_ratio` | V-shape vs. flat-bottom ratio |
| 9 | `ingress_egress_ratio` | Ingress steepness metric |
| 10 | `duty_cycle` | duration / period |
| 11 | `flux_std` | Out-of-transit scatter |
| 12 | `rp_rs` | Planet-to-star radius ratio √(depth) |

---

## Classification Labels

| Label | Code | Description |
|-------|------|-------------|
| `planet_transit` | 0 | Confirmed / candidate exoplanet |
| `eclipsing_binary` | 1 | Grazing or total EB |
| `blend` | 2 | Background EB / diluted signal |
| `stellar_variability` | 3 | Starspots, pulsations |
| `noise` | 4 | Instrumental / low-SNR artifact |

---

## Python API

```python
from src import (
    load_catalog, fetch_light_curve, preprocess,
    detect_signal, extract_features,
    load_model, classify_signal,
    fit_transit_model, visualize_result,
    process_star, run_batch,
)

# Single star (all steps)
result = process_star(307210830)
print(result["classification"], result["confidence"])

# Batch
summary_df = run_batch("data/tic_catalog.csv", n_stars=20)

# Manual step-by-step
lc = fetch_light_curve(307210830)
lc = preprocess(lc)
cand = detect_signal(lc)
features = extract_features(lc, cand)
model = load_model("models/classifier.joblib")
label, probs = classify_signal(features, model)
fit = fit_transit_model(lc, cand)
fig = visualize_result(lc, cand, label, probs, fit, tic_id=307210830)
```

---

## Dashboard Features

The Streamlit app (`app.py`) provides:

- **🔭 Single Star** — TIC ID input → animated pipeline steps → classification card → interactive Plotly LC + phase-fold → periodogram → feature table → JSON/PNG download
- **📊 Batch Run** — process N catalog stars → results table → summary CSV download
- **🤖 Train Model** — upload labels → train → feature importance chart

---

## Extending the Pipeline

### Add a new feature

Edit `src/features.py`:
1. Add name to `FEATURE_NAMES`.
2. Compute value in `extract_features()`.
3. Retrain the classifier.

### Use a CNN classifier

Replace the `classify_signal` call in `src/pipeline.py` with a TensorFlow/PyTorch model that takes the phase-folded light curve as a 1-D input.

### Bayesian fitting with PyMC

Replace `src/fitting.py` with a `pymc` model for full posterior inference and corner plots.

---

## Requirements

See [`requirements.txt`](requirements.txt).  Key dependencies:

- `lightkurve >= 2.4`
- `transitleastsquares >= 1.0.31`
- `batman-package >= 2.4.9`
- `scikit-learn >= 1.3`
- `xgboost >= 2.0`
- `emcee >= 3.1`
- `streamlit >= 1.28`

---

## License

MIT — free to use and modify for research and educational purposes.
# ISRO-challenge-7
