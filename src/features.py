"""
src/features.py
===============
Feature extraction for transit-signal classification.

Function
--------
extract_features(lc, candidate)
    Compute a 12-feature vector from a preprocessed light curve and its
    CandidateSignal, suitable for training / running the ML classifier.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from lightkurve import LightCurve
from .preprocessing import _arr

from .detection import CandidateSignal, _phase_fold

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

FEATURE_NAMES = [
    "period_days",          # orbital period
    "duration_hrs",         # transit duration in hours
    "depth_ppm",            # transit depth in ppm
    "snr",                  # signal-to-noise ratio
    "sde",                  # signal detection efficiency (TLS; NaN→0 for BLS)
    "odd_even_ratio",       # |odd_depth - even_depth| / mean_depth  (EB diagnostic)
    "secondary_depth_ppm",  # depth at phase 0.5 (secondary eclipse; EB diagnostic)
    "shape_ratio",          # transit shape metric: V-shape vs U-shape
    "ingress_egress_ratio", # ingress-to-duration ratio
    "duty_cycle",           # duration / period
    "flux_std",             # out-of-transit scatter (scatter metric)
    "rp_rs",                # planet-to-star radius ratio (sqrt of depth)
]

NUM_FEATURES = len(FEATURE_NAMES)


def extract_features(
    lc: LightCurve,
    candidate: CandidateSignal,
) -> np.ndarray:
    """
    Compute a fixed-length feature vector from a light curve and its
    best-fit periodic-signal candidate.

    Parameters
    ----------
    lc : LightCurve
        Preprocessed, normalised TESS light curve.
    candidate : CandidateSignal
        Output of ``detect_signal()``.

    Returns
    -------
    np.ndarray, shape (NUM_FEATURES,)
        Feature vector in the order defined by ``FEATURE_NAMES``.
        NaN values are filled with 0.0 where appropriate so the vector
        can be fed directly to scikit-learn classifiers.
    """
    if not candidate.is_valid():
        logger.warning("CandidateSignal is invalid; returning zero feature vector.")
        return np.zeros(NUM_FEATURES)

    t = _arr(lc.time)
    f = _arr(lc.flux)

    # ── Period, duration, depth ──────────────────────────────────────────────
    period = candidate.period           # days
    duration_hrs = candidate.duration   # already in hours
    depth_ppm = candidate.depth_ppm
    snr = _safe(candidate.snr, 0.0)
    sde = _safe(candidate.sde, 0.0)
    rp_rs = _safe(candidate.rp_rs, 0.0)

    # ── Odd-even depth ratio ─────────────────────────────────────────────────
    odd = candidate.odd_depth
    even = candidate.even_depth
    mean_depth = candidate.depth if candidate.depth > 0 else np.nan
    if np.isfinite(odd) and np.isfinite(even) and np.isfinite(mean_depth) and mean_depth != 0:
        odd_even_ratio = abs(odd - even) / mean_depth
    else:
        odd_even_ratio = 0.0

    # ── Secondary eclipse depth ──────────────────────────────────────────────
    sec_depth_ppm = (_safe(candidate.secondary_depth, 0.0)) * 1e6

    # ── Transit shape ratio (V vs U) ─────────────────────────────────────────
    # Computed from the phase-folded in-transit profile.
    shape_ratio = _compute_shape_ratio(t, f, period, candidate.t0, duration_hrs / 24.0)

    # ── Ingress-to-duration ratio ─────────────────────────────────────────────
    ingress_egress_ratio = _compute_ingress_ratio(t, f, period, candidate.t0, duration_hrs / 24.0)

    # ── Duty cycle ───────────────────────────────────────────────────────────
    duty_cycle = (duration_hrs / 24.0) / period if period > 0 else 0.0

    # ── Out-of-transit scatter ────────────────────────────────────────────────
    flux_std = _out_of_transit_std(t, f, period, candidate.t0, duration_hrs / 24.0)

    features = np.array([
        period,
        duration_hrs,
        _safe(depth_ppm, 0.0),
        snr,
        sde,
        odd_even_ratio,
        sec_depth_ppm,
        shape_ratio,
        ingress_egress_ratio,
        duty_cycle,
        flux_std,
        rp_rs,
    ], dtype=np.float64)

    # Replace any remaining NaN/Inf with 0
    features = np.where(np.isfinite(features), features, 0.0)

    logger.debug(
        "Features extracted: %s",
        dict(zip(FEATURE_NAMES, np.round(features, 4))),
    )
    return features


def features_to_dict(features: np.ndarray) -> dict:
    """Convert a feature vector to a labelled dictionary."""
    return {name: float(val) for name, val in zip(FEATURE_NAMES, features)}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _safe(value, default: float) -> float:
    """Return value if finite, else default."""
    try:
        v = float(value)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _phase_fold_lc(
    t: np.ndarray, f: np.ndarray, period: float, t0: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted (phase, flux) arrays folded at the given period."""
    phase = _phase_fold(t, period, t0)
    sort_idx = np.argsort(phase)
    return phase[sort_idx], f[sort_idx]


def _in_transit_mask(
    t: np.ndarray, period: float, t0: float, duration_days: float
) -> np.ndarray:
    """Boolean mask: True inside any transit window."""
    phase = _phase_fold(t, period, t0)
    return np.abs(phase) < (duration_days / period / 2.0)


def _compute_shape_ratio(
    t: np.ndarray, f: np.ndarray,
    period: float, t0: float, duration_days: float,
) -> float:
    """
    Transit shape ratio (V-shape vs. flat-bottom U-shape).

    Method:
      Split the in-transit region into an inner half (flat bottom) and
      outer quarters (ingress/egress limbs).  A flat-bottomed transit
      (planet) has limb flux ≈ mid flux → ratio ≈ 1.
      A V-shaped transit (EB grazing) has limb flux > mid flux → ratio > 1.
    """
    phase = _phase_fold(t, period, t0)
    half_dur = duration_days / period / 2.0
    in_full = np.abs(phase) < half_dur
    in_inner = np.abs(phase) < half_dur / 2.0

    if in_full.sum() < 6 or in_inner.sum() < 3:
        return np.nan

    mean_inner = float(np.nanmedian(f[in_inner]))
    mean_limb = float(np.nanmedian(f[in_full & ~in_inner]))

    if mean_inner == 0 or np.isnan(mean_inner):
        return np.nan

    # depth_inner / depth_limb; flat bottom → ratio ≈ 1
    depth_inner = 1.0 - mean_inner
    depth_limb = 1.0 - mean_limb
    if depth_limb == 0:
        return 1.0
    return float(np.clip(depth_inner / depth_limb, 0.0, 5.0))


def _compute_ingress_ratio(
    t: np.ndarray, f: np.ndarray,
    period: float, t0: float, duration_days: float,
) -> float:
    """
    Estimate the ingress fraction (ingress time / total duration).
    A sharp-ingress box = pure planet transit.
    A gradual ramp = V-shape EB or blended source.
    Computed via a linear fit to the ingress limb.
    """
    phase = _phase_fold(t, period, t0)
    half_dur = duration_days / period / 2.0

    # Select ingress: from -half_dur to -half_dur/2
    ingress_mask = (phase >= -half_dur) & (phase < -half_dur / 2.0)
    if ingress_mask.sum() < 4:
        return 0.5  # default

    ph_in = phase[ingress_mask]
    fl_in = f[ingress_mask]

    # Fit a line; steeper slope → faster ingress
    try:
        slope, _ = np.polyfit(ph_in, fl_in, 1)
        # Normalise: ratio between 0 (infinitely slow) and 1 (instantaneous)
        max_slope = (1.0 - float(np.nanmin(fl_in))) / (half_dur / 2.0 + 1e-10)
        ratio = float(np.clip(abs(slope) / (max_slope + 1e-10), 0, 1))
    except Exception:
        ratio = 0.5
    return ratio


def _out_of_transit_std(
    t: np.ndarray, f: np.ndarray,
    period: float, t0: float, duration_days: float,
) -> float:
    """Compute flux standard deviation outside of transit windows."""
    mask = _in_transit_mask(t, period, t0, duration_days)
    oot = f[~mask]
    if len(oot) < 10:
        return float(np.nanstd(f))
    return float(np.nanstd(oot))
