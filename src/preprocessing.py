"""
src/preprocessing.py
====================
Light-curve cleaning and detrending pipeline.

Function
--------
preprocess(lc, sigma_lower, sigma_upper, window_length, polyorder)
    Remove NaNs, clip outliers, apply Savitzky-Golay detrending
    via lightkurve's built-in flatten(), then normalise flux to
    median = 1.0 with uncertainty propagation.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from scipy.signal import savgol_filter
import lightkurve as lk
from lightkurve import LightCurve

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Safe array extractor — handles Quantity, MaskedNDArray, plain ndarray
# ---------------------------------------------------------------------------

def _arr(col) -> np.ndarray:
    """
    Extract a plain numpy float64 array from any lightkurve column type.

    lightkurve >= 2.x returns astropy ``Quantity`` objects for flux/time,
    but after stitching multiple sectors the result may be an astropy
    ``MaskedNDArray`` which does NOT have a ``.value`` attribute.

    This helper handles all three cases:
      - ``astropy.units.Quantity``  → ``.value``
      - ``numpy.ma.MaskedArray``    → ``.filled(np.nan)``
      - plain ``numpy.ndarray``     → returned as-is
    """
    if col is None:
        return np.array([])
    # astropy Quantity (has .value)
    if hasattr(col, "value"):
        raw = col.value
    # masked array
    elif hasattr(col, "filled"):
        raw = col.filled(np.nan)
    else:
        raw = np.asarray(col)
    return np.asarray(raw, dtype=np.float64)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess(
    lc: LightCurve,
    sigma_lower: float = 5.0,
    sigma_upper: float = 5.0,
    window_length: int = 401,      # must be odd; ~0.5 day at 2-min cadence
    polyorder: int = 3,
    use_savgol: bool = True,
) -> LightCurve:
    """
    Clean and detrend a TESS light curve.

    Processing chain
    ----------------
    0. Sanitise: convert any MaskedNDArray columns to plain float arrays
       so subsequent steps never see masked-array surprises.
    1. Remove cadences with NaN flux or flux-error.
    2. Remove sigma-clipped flux outliers.
    3. Detrend with Savitzky-Golay filter or lightkurve's built-in flatten().
    4. Normalise flux so that the median equals 1.0; propagate flux errors.

    Parameters
    ----------
    lc : LightCurve
        Raw lightkurve LightCurve object (e.g. from SPOC pipeline).
    sigma_lower : float
        Lower sigma threshold for outlier removal (>= 5 preserves transits).
    sigma_upper : float
        Upper sigma threshold for outlier removal (removes spikes/flares).
    window_length : int
        Savitzky-Golay filter window length in cadences (must be odd).
    polyorder : int
        Polynomial order for Savitzky-Golay smoothing.
    use_savgol : bool
        If True, apply SG filter; if False, use lightkurve's flatten().

    Returns
    -------
    LightCurve
        Cleaned, detrended, normalised light curve.
    """
    if lc is None or len(lc) == 0:
        raise ValueError("Received empty or None LightCurve.")

    n_raw = len(lc)
    logger.debug("Preprocessing: starting with %d cadences.", n_raw)

    # Step 0: Sanitise columns (MaskedNDArray -> plain float)
    lc = _sanitise(lc)

    # Step 1: Remove NaNs
    lc = lc.remove_nans()
    logger.debug("After NaN removal: %d cadences.", len(lc))

    # Step 2: Outlier removal
    lc = lc.remove_outliers(sigma_lower=sigma_lower, sigma_upper=sigma_upper)
    logger.debug("After outlier removal: %d cadences (removed %d).",
                 len(lc), n_raw - len(lc))

    # Step 3: Detrending
    if use_savgol:
        lc = _detrend_savgol(lc, window_length=window_length, polyorder=polyorder)
    else:
        lc = lc.flatten(window_length=window_length, polyorder=polyorder)

    # Step 4: Normalise flux to median = 1.0
    lc = _normalise(lc)

    logger.info(
        "Preprocessing complete: %d / %d cadences retained, "
        "flux median=%.4f, std=%.4f.",
        len(lc), n_raw,
        float(np.nanmedian(_arr(lc.flux))),
        float(np.nanstd(_arr(lc.flux))),
    )
    return lc


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _sanitise(lc: LightCurve) -> LightCurve:
    """
    Convert any MaskedNDArray columns in the light curve to plain float arrays.
    This is necessary after lightkurve stitches multiple sectors because the
    stitched result may contain masked arrays that lack a .value attribute.
    """
    flux_arr = _arr(lc.flux)
    time_arr = _arr(lc.time)

    kwargs = {
        "time": time_arr,
        "flux": flux_arr,
    }

    if lc.flux_err is not None:
        kwargs["flux_err"] = _arr(lc.flux_err)

    try:
        if hasattr(lc, "centroid_col") and lc.centroid_col is not None:
            kwargs["centroid_col"] = _arr(lc.centroid_col)
        if hasattr(lc, "centroid_row") and lc.centroid_row is not None:
            kwargs["centroid_row"] = _arr(lc.centroid_row)
    except Exception:
        pass

    clean_lc = LightCurve(**kwargs)

    # Copy metadata
    for attr in ("label", "targetid", "sector", "camera", "ccd",
                 "ra", "dec", "mission", "author"):
        try:
            val = getattr(lc, attr, None)
            if val is not None:
                setattr(clean_lc, attr, val)
        except Exception:
            pass

    return clean_lc


def _detrend_savgol(
    lc: LightCurve, window_length: int = 401, polyorder: int = 3
) -> LightCurve:
    """
    Apply a Savitzky-Golay filter to remove long-timescale systematics.
    """
    flux = _arr(lc.flux).copy()
    n = len(flux)

    # Ensure window is valid
    wl = min(window_length, n - 1)
    if wl % 2 == 0:
        wl -= 1
    if wl < polyorder + 2:
        logger.warning("SG window too small (%d); skipping detrend.", wl)
        return lc

    # Interpolate NaNs before SG filter
    nans = np.isnan(flux)
    if nans.any():
        xp = np.where(~nans)[0]
        flux[nans] = np.interp(np.where(nans)[0], xp, flux[xp])

    trend = savgol_filter(flux, window_length=wl, polyorder=polyorder)
    trend = np.where(np.abs(trend) < 1e-10, 1e-10, trend)
    detrended_flux = flux / trend

    new_lc = lc.copy()
    new_lc["flux"] = detrended_flux

    if lc.flux_err is not None:
        new_lc["flux_err"] = _arr(lc.flux_err) / np.abs(trend)

    return new_lc


def _normalise(lc: LightCurve) -> LightCurve:
    """
    Normalise flux so that the median equals 1.0 (relative flux units).
    Propagates flux errors accordingly.
    """
    flux = _arr(lc.flux)
    med = float(np.nanmedian(flux))
    if med == 0:
        logger.warning("Median flux is zero; skipping normalisation.")
        return lc

    new_lc = lc.copy()
    new_lc["flux"] = flux / med

    if lc.flux_err is not None:
        new_lc["flux_err"] = _arr(lc.flux_err) / abs(med)

    return new_lc


def quality_metrics(lc: LightCurve) -> dict:
    """
    Compute basic data-quality metrics for a preprocessed light curve.

    Returns
    -------
    dict with keys: n_cadences, time_span_days, cadence_min_s,
                    flux_std, flux_median, fraction_filled
    """
    t = _arr(lc.time)
    f = _arr(lc.flux)

    time_span = float(np.ptp(t)) if len(t) > 1 else 0.0
    cadence_s = float(np.nanmedian(np.diff(t)) * 86400) if len(t) > 1 else np.nan

    expected = (time_span * 86400 / cadence_s) if cadence_s > 0 else 1
    fraction_filled = len(t) / max(expected, 1)

    return {
        "n_cadences": len(t),
        "time_span_days": time_span,
        "cadence_min_s": cadence_s,
        "flux_std": float(np.nanstd(f)),
        "flux_median": float(np.nanmedian(f)),
        "fraction_filled": min(fraction_filled, 1.0),
    }
