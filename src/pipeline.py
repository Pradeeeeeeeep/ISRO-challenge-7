"""
src/pipeline.py
===============
Top-level orchestration: ``process_star`` and ``run_batch``.

process_star(tic_id, ...)
    Chain steps 2–9 for a single TIC ID; return a structured result dict.

run_batch(catalog_csv, n_stars, ...)
    Iterate over N stars from a TIC catalog, collect results, write CSV.
"""

from __future__ import annotations

import json
import logging
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .ingestion import load_catalog, fetch_light_curve
from .preprocessing import preprocess
from .detection import detect_signal, CandidateSignal
from .features import extract_features
from .classifier import classify_signal, load_model, LABEL_MAP
from .fitting import fit_transit_model
from .visualization import visualize_result

logger = logging.getLogger(__name__)

# Default paths (relative to project root)
_DEFAULT_MODEL = Path(__file__).parent.parent / "models" / "classifier.joblib"
_DEFAULT_OUTPUTS = Path(__file__).parent.parent / "outputs"


# ---------------------------------------------------------------------------
# Single-star processing
# ---------------------------------------------------------------------------

def process_star(
    tic_id: int,
    model_path: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
    detection_method: str = "BLS",
    fitting_method: str = "MAP",
    period_min: float = 0.5,
    period_max: float = 50.0,
    save_plot: bool = True,
    write_json: bool = True,
) -> dict[str, Any]:
    """
    Run the full exoplanet transit detection pipeline for a single TIC ID.

    Steps
    -----
    1. Fetch light curve (MAST).
    2. Preprocess (detrend, normalise).
    3. Detect periodic signal (TLS → BLS).
    4. Extract features.
    5. Classify signal (ML model).
    6. Fit Mandel-Agol transit model.
    7. Visualise result (matplotlib PNG + Plotly fig).
    8. Return structured result dict.

    Parameters
    ----------
    tic_id : int
        TESS Input Catalog identifier.
    model_path : str or Path, optional
        Path to saved joblib classifier.  If None, uses default location.
        If the file does not exist, classification is skipped (label = "unknown").
    output_dir : str or Path, optional
        Directory for plots and JSON outputs.
    detection_method : str
        ``"auto"`` / ``"TLS"`` / ``"BLS"``.
    fitting_method : str
        ``"MAP"`` / ``"MCMC"`` / ``"auto"``.
    period_min, period_max : float
        Period search bounds [days].
    save_plot : bool
        Whether to save a PNG figure.
    write_json : bool
        Whether to write a per-star JSON result file.

    Returns
    -------
    dict with keys:
        tic_id, status, classification, confidence, probabilities,
        candidate (dict), fit (dict), elapsed_s, plot_path.
    """
    t_start = time.time()
    result: dict[str, Any] = {
        "tic_id": tic_id,
        "status": "failed",
        "classification": "unknown",
        "confidence": 0.0,
        "probabilities": {},
        "candidate": {},
        "fit": {},
        "elapsed_s": 0.0,
        "plot_path": None,
        "error": None,
    }

    output_dir = Path(output_dir or _DEFAULT_OUTPUTS)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    try:
        # ── Step 1: Fetch light curve ──────────────────────────────────────
        logger.info("[TIC %d] Fetching light curve ...", tic_id)
        lc = fetch_light_curve(tic_id)
        if lc is None:
            result["error"] = "Light curve download failed."
            return result

        # ── Step 2: Preprocess ─────────────────────────────────────────────
        logger.info("[TIC %d] Preprocessing ...", tic_id)
        lc = preprocess(lc)

        # ── Step 3: Detect signal ──────────────────────────────────────────
        logger.info("[TIC %d] Detecting transit signal ...", tic_id)
        candidate = detect_signal(
            lc,
            method=detection_method,
            period_min=period_min,
            period_max=period_max,
        )

        # ── Step 4: Extract features ───────────────────────────────────────
        logger.info("[TIC %d] Extracting features ...", tic_id)
        features = extract_features(lc, candidate)

        # ── Step 5: Classify ──────────────────────────────────────────────
        model_path = Path(model_path or _DEFAULT_MODEL)
        if model_path.exists():
            logger.info("[TIC %d] Classifying signal ...", tic_id)
            model = load_model(model_path)
            classification, probabilities = classify_signal(features, model)
        else:
            logger.warning(
                "[TIC %d] No model found at %s; skipping classification.",
                tic_id, model_path,
            )
            classification = _heuristic_classify(candidate)
            probabilities = {classification: 1.0}

        confidence = float(probabilities.get(classification, 0.0))

        # ── Step 6: Fit transit model ──────────────────────────────────────
        logger.info("[TIC %d] Fitting transit model ...", tic_id)
        fit_result = fit_transit_model(lc, candidate, method=fitting_method)

        # ── Step 7: Visualise ──────────────────────────────────────────────
        plot_path: Optional[Path] = (
            plots_dir / f"TIC{tic_id}.png" if save_plot else None
        )
        logger.info("[TIC %d] Generating visualisation ...", tic_id)
        plotly_fig = visualize_result(
            lc=lc,
            candidate=candidate,
            classification=classification,
            probabilities=probabilities,
            fit_result=fit_result,
            save_path=plot_path,
            tic_id=tic_id,
        )

        # ── Assemble result ────────────────────────────────────────────────
        result.update({
            "status": "success",
            "classification": classification,
            "confidence": confidence,
            "probabilities": probabilities,
            "candidate": candidate.to_dict(),
            "fit": fit_result.to_dict(),
            "plot_path": str(plot_path) if plot_path else None,
        })

        # ── Write JSON ────────────────────────────────────────────────────
        if write_json:
            json_path = output_dir / f"TIC{tic_id}.json"
            with open(json_path, "w") as fp:
                # Exclude non-serialisable plotly figure
                json.dump(result, fp, indent=2, default=str)
            logger.info("[TIC %d] Result written to %s", tic_id, json_path)

    except Exception as exc:
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
        logger.error("[TIC %d] Pipeline error: %s", tic_id, exc, exc_info=True)

    result["elapsed_s"] = round(time.time() - t_start, 2)
    logger.info(
        "[TIC %d] Done in %.1f s — %s (%s, %.1f%% confidence).",
        tic_id, result["elapsed_s"],
        result["status"], result["classification"], result["confidence"] * 100,
    )
    return result


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def run_batch(
    catalog_csv: str | Path,
    n_stars: int = 10,
    model_path: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
    tmag_limit: float = 13.0,
    max_workers: int = 1,
    detection_method: str = "BLS",
    fitting_method: str = "MAP",
    period_min: float = 0.5,
    period_max: float = 50.0,
) -> pd.DataFrame:
    """
    Run the pipeline over the first N stars in a TIC catalog CSV.

    Parameters
    ----------
    catalog_csv : str or Path
        Path to the TIC catalog CSV.
    n_stars : int
        Maximum number of stars to process.
    model_path : str or Path, optional
        Path to trained classifier joblib.
    output_dir : str or Path, optional
        Root output directory for plots, JSONs, and summary CSV.
    tmag_limit : float
        Magnitude cutoff for target selection.
    max_workers : int
        Number of parallel workers (1 = serial; network I/O limits benefit
        from 2–4 workers).
    detection_method, fitting_method : str
        Passed through to ``process_star``.
    period_min, period_max : float
        Passed through to ``process_star``.

    Returns
    -------
    pd.DataFrame
        Summary table with one row per processed star.
    """
    catalog_csv = Path(catalog_csv)
    output_dir = Path(output_dir or _DEFAULT_OUTPUTS)
    output_dir.mkdir(parents=True, exist_ok=True)

    df_catalog = load_catalog(catalog_csv, tmag_limit=tmag_limit)
    tic_ids = df_catalog["TIC_ID"].tolist()[:n_stars]
    logger.info("Batch run: processing %d / %d stars from %s.",
                len(tic_ids), len(df_catalog), catalog_csv)

    star_kwargs = dict(
        model_path=model_path,
        output_dir=output_dir,
        detection_method=detection_method,
        fitting_method=fitting_method,
        period_min=period_min,
        period_max=period_max,
    )

    results: list[dict] = []

    if max_workers == 1:
        # Serial execution (safe for most environments)
        for tic_id in tic_ids:
            res = process_star(tic_id, **star_kwargs)
            results.append(res)
    else:
        # Parallel execution via ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(process_star, tic_id, **star_kwargs): tic_id
                for tic_id in tic_ids
            }
            for future in as_completed(futures):
                tic_id = futures[future]
                try:
                    res = future.result()
                    results.append(res)
                except Exception as exc:
                    logger.error("Worker error for TIC %d: %s", tic_id, exc)
                    results.append({
                        "tic_id": tic_id, "status": "error", "error": str(exc)
                    })

    # Build summary DataFrame
    summary_rows = []
    for r in results:
        cand = r.get("candidate") or {}
        fit = r.get("fit") or {}
        row = {
            "tic_id": r.get("tic_id"),
            "status": r.get("status"),
            "classification": r.get("classification"),
            "confidence": r.get("confidence"),
            "period_days": cand.get("period_days"),
            "depth_ppm": cand.get("depth_ppm"),
            "duration_hrs": cand.get("duration_hrs"),
            "snr": cand.get("snr"),
            "sde": cand.get("sde"),
            "rp_rs": fit.get("rp_rs"),
            "rp_rs_err": fit.get("rp_rs_err"),
            "chi2_reduced": fit.get("chi2_reduced"),
            "detection_method": cand.get("method"),
            "fit_method": fit.get("method"),
            "elapsed_s": r.get("elapsed_s"),
            "plot_path": r.get("plot_path"),
            "error": r.get("error"),
        }
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    # Save summary CSV
    summary_csv = output_dir / "summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    logger.info("Summary CSV written to %s (%d rows).", summary_csv, len(summary_df))

    # Print a compact table to stdout
    _print_summary(summary_df)

    return summary_df


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _heuristic_classify(candidate: CandidateSignal) -> str:
    """
    Rule-based fallback classifier when no ML model is available.
    Uses the odd-even depth ratio and secondary eclipse depth.
    """
    if not candidate.is_valid():
        return "noise"

    # Secondary eclipse > 20% of primary → EB
    if (
        np.isfinite(candidate.secondary_depth)
        and np.isfinite(candidate.depth)
        and candidate.depth > 0
        and candidate.secondary_depth / candidate.depth > 0.2
    ):
        return "eclipsing_binary"

    # Odd-even ratio > 0.3 → EB
    if (
        np.isfinite(candidate.odd_depth)
        and np.isfinite(candidate.even_depth)
        and np.isfinite(candidate.depth)
        and candidate.depth > 0
    ):
        ratio = abs(candidate.odd_depth - candidate.even_depth) / candidate.depth
        if ratio > 0.3:
            return "eclipsing_binary"

    # Very deep (> 3%) → EB or blend
    if np.isfinite(candidate.depth) and candidate.depth > 0.03:
        return "blend"

    # Low SNR → noise
    if np.isfinite(candidate.snr) and candidate.snr < 7.0:
        return "noise"

    return "planet_transit"


def _print_summary(df: pd.DataFrame) -> None:
    cols = ["tic_id", "status", "classification", "confidence",
            "period_days", "depth_ppm", "snr", "elapsed_s"]
    available = [c for c in cols if c in df.columns]
    try:
        with pd.option_context("display.max_rows", 50, "display.width", 120):
            print("\n" + "═" * 100)
            print("  EXOPLANET TRANSIT PIPELINE — BATCH SUMMARY")
            print("═" * 100)
            print(df[available].to_string(index=False))
            print("═" * 100 + "\n")
    except Exception:
        pass
