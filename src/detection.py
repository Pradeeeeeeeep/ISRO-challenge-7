"""
src/detection.py
================
Periodic transit-signal detection.

Primary method : Transit Least Squares (TLS) — Hippke & Heller (2019)
Fallback method: Box Least Squares (BLS) via astropy.timeseries

Classes
-------
CandidateSignal
    Dataclass holding all outputs from a detection run.

Functions
---------
detect_signal(lc, method, period_min, period_max)
    Run TLS (preferred) or BLS and return a CandidateSignal.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from lightkurve import LightCurve
from .preprocessing import _arr

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class CandidateSignal:
    """
    Container for the best periodic-signal candidate detected in a light curve.

    Attributes
    ----------
    period : float
        Best-fit orbital period [days].
    period_err : float
        Uncertainty on the period [days].
    t0 : float
        Reference mid-transit time [BTJD].
    duration : float
        Transit duration [hours].
    depth : float
        Transit depth as fractional flux dip (e.g. 0.012 = 1.2 %).
    depth_ppm : float
        Transit depth in ppm.
    snr : float
        Signal-to-noise ratio (from TLS SDE or BLS SNR).
    sde : float
        Signal Detection Efficiency (TLS-specific; NaN for BLS).
    power_spectrum : Optional[tuple]
        (periods, power) arrays from the periodogram.
    method : str
        Detection method used: ``"TLS"`` or ``"BLS"``.
    in_transit_mask : Optional[np.ndarray]
        Boolean mask True at cadences within transit windows.
    transit_times : list[float]
        All mid-transit times within the data baseline.
    odd_depth : float
        Transit depth for odd transits (diagnostic for EBs).
    even_depth : float
        Transit depth for even transits (diagnostic for EBs).
    secondary_depth : float
        Depth at phase 0.5 (secondary eclipse proxy).
    rp_rs : float
        Planet-to-star radius ratio (sqrt of depth).
    """
    period: float = np.nan
    period_err: float = np.nan
    t0: float = np.nan
    duration: float = np.nan          # hours
    depth: float = np.nan             # fractional
    depth_ppm: float = np.nan
    snr: float = np.nan
    sde: float = np.nan
    power_spectrum: Optional[tuple] = field(default=None, repr=False)
    method: str = "NONE"
    in_transit_mask: Optional[np.ndarray] = field(default=None, repr=False)
    transit_times: list = field(default_factory=list)
    odd_depth: float = np.nan
    even_depth: float = np.nan
    secondary_depth: float = np.nan
    rp_rs: float = np.nan

    def is_valid(self) -> bool:
        """Return True if a plausible signal was found."""
        return not (np.isnan(self.period) or self.period <= 0)

    def to_dict(self) -> dict:
        """Serialise to a plain dictionary (JSON-safe)."""
        return {
            "period": round(float(self.period), 6) if not np.isnan(self.period) else None,
            "period_err": round(float(self.period_err), 6) if not np.isnan(self.period_err) else None,
            "t0": round(float(self.t0), 6) if not np.isnan(self.t0) else None,
            "duration_hrs": round(float(self.duration), 4) if not np.isnan(self.duration) else None,
            "depth": round(float(self.depth), 8) if not np.isnan(self.depth) else None,
            "depth_ppm": round(float(self.depth_ppm), 2) if not np.isnan(self.depth_ppm) else None,
            "snr": round(float(self.snr), 2) if not np.isnan(self.snr) else None,
            "sde": round(float(self.sde), 2) if not np.isnan(self.sde) else None,
            "method": self.method,
            "rp_rs": round(float(self.rp_rs), 6) if not np.isnan(self.rp_rs) else None,
            "odd_depth": round(float(self.odd_depth), 8) if not np.isnan(self.odd_depth) else None,
            "even_depth": round(float(self.even_depth), 8) if not np.isnan(self.even_depth) else None,
            "secondary_depth": round(float(self.secondary_depth), 8) if not np.isnan(self.secondary_depth) else None,
        }


# ---------------------------------------------------------------------------
# Main detection function
# ---------------------------------------------------------------------------

# Maximum cadences fed to TLS/BLS — larger LCs are block-averaged first.
# 30,000 points ≈ ~1 sector at 2-min cadence, enough for good period recovery.
_MAX_CADENCES_FOR_SEARCH = 20_000  # 20k pts → BLS < 0.5s
# Number of CPU threads for TLS (use_threads) and BLS parallel period grid
_N_THREADS = 4


def _downsample(t: np.ndarray, f: np.ndarray, fe: np.ndarray,
                max_pts: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Block-average a time series down to at most *max_pts* cadences.
    Preserves transit signals because block size stays < typical transit
    duration (~hours) for reasonable cadence / baseline combinations.
    """
    n = len(t)
    if n <= max_pts:
        return t, f, fe
    block = max(1, n // max_pts)
    n_blocks = n // block
    t_ds = t[:n_blocks * block].reshape(n_blocks, block).mean(axis=1)
    f_ds = f[:n_blocks * block].reshape(n_blocks, block).mean(axis=1)
    # Propagate errors: σ_block = sqrt(mean(σ²)) / sqrt(block)
    fe_ds = np.sqrt(
        (fe[:n_blocks * block] ** 2).reshape(n_blocks, block).mean(axis=1)
    ) / np.sqrt(block)
    logger.info(
        "Downsampled LC %d → %d cadences (block=%d) for faster detection.",
        n, n_blocks, block,
    )
    return t_ds, f_ds, fe_ds


def detect_signal(
    lc: LightCurve,
    method: str = "auto",
    period_min: float = 0.5,
    period_max: float = 50.0,
    n_transit_min: int = 2,
    use_stellar_params: bool = True,
    n_threads: int = _N_THREADS,
) -> CandidateSignal:
    """
    Detect the strongest periodic transit-like signal in a light curve.

    Parameters
    ----------
    lc : LightCurve
        Preprocessed, normalised light curve.
    method : str
        ``"TLS"`` — force Transit Least Squares.
        ``"BLS"`` — force Box Least Squares.
        ``"auto"`` (default) — try TLS first, fall back to BLS on failure.
    period_min, period_max : float
        Search range for orbital periods [days].
    n_transit_min : int
        Minimum number of transits required to report a detection.
    use_stellar_params : bool
        If True, extract stellar radius / mass from ``lc.meta`` and pass
        them to TLS for a physically informed search.
    n_threads : int
        CPU threads to use for TLS (default 4).  Set to 1 for debugging.

    Returns
    -------
    CandidateSignal
        Best-fit candidate (check ``.is_valid()`` before using).
    """
    if lc is None or len(lc) < 50:
        logger.warning("Light curve too short for detection (<%d points).", 50)
        return CandidateSignal()

    method = method.upper() if method != "auto" else "auto"

    if method in ("TLS", "auto"):
        candidate = _run_tls(
            lc, period_min, period_max, n_transit_min,
            use_stellar_params, n_threads=n_threads,
        )
        if candidate.is_valid():
            return candidate
        if method == "TLS":
            logger.warning("TLS returned no valid signal.")
            return candidate

    # Fallback to BLS
    logger.info("Falling back to BLS detection.")
    return _run_bls(lc, period_min, period_max, n_transit_min, n_threads=n_threads)


# ---------------------------------------------------------------------------
# TLS implementation
# ---------------------------------------------------------------------------

def _tls_worker(t_, f_, fe_, kw_):
    from transitleastsquares import transitleastsquares as _tls
    return _tls(t_, f_, fe_).power(**kw_)


def _run_tls(
    lc: LightCurve,
    period_min: float,
    period_max: float,
    n_transit_min: int,
    use_stellar_params: bool,
    n_threads: int = _N_THREADS,
) -> CandidateSignal:
    """Run Transit Least Squares and parse results into CandidateSignal."""
    try:
        from transitleastsquares import transitleastsquares  # type: ignore
    except ImportError:
        logger.error("transitleastsquares not installed. pip install transitleastsquares")
        return CandidateSignal()

    t = _arr(lc.time)
    f = _arr(lc.flux)
    fe = _arr(lc.flux_err) if lc.flux_err is not None else np.full_like(f, np.nanstd(f))

    # Remove any remaining NaNs / Infs
    mask = np.isfinite(t) & np.isfinite(f) & np.isfinite(fe)
    t, f, fe = t[mask], f[mask], fe[mask]

    # Downsample large light curves for speed
    t, f, fe = _downsample(t, f, fe, _MAX_CADENCES_FOR_SEARCH)

    kwargs: dict = {
        "period_min": period_min,
        "period_max": min(period_max, np.ptp(t) / n_transit_min),
        "n_transit_min": n_transit_min,
        "show_progress_bar": False,
        "use_threads": max(1, n_threads),  # multi-thread TLS grid search
    }

    # Optionally pass stellar parameters for a more physical search
    if use_stellar_params and hasattr(lc, "meta"):
        for kw_tls, kw_meta in [
            ("R_star", "RADIUS"),
            ("M_star", "TEFF"),     # TLS expects Msun; TEFF is a proxy, replaced below
            ("u", "CDPP5_0"),       # placeholder; real LD from TEFF/LOGG
        ]:
            pass  # stellar params integration is done below
        r_star = lc.meta.get("RADIUS", 1.0) or 1.0  # solar radii
        kwargs["R_star"] = float(r_star)

    # TLS timeout guard — macOS numba thread pool can freeze indefinitely.
    # Run in a separate process with 90s hard timeout; if it hangs fall back to BLS.
    _TLS_TIMEOUT_S = 90

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeout
            with ProcessPoolExecutor(max_workers=1) as exe:
                future = exe.submit(_tls_worker, t, f, fe, kwargs)
                try:
                    results = future.result(timeout=_TLS_TIMEOUT_S)
                except FuturesTimeout:
                    logger.warning("TLS timed out after %ds — falling back to BLS.", _TLS_TIMEOUT_S)
                    # Manually SIGKILL the child processes in the executor to prevent context manager from blocking
                    for pid in list(exe._processes.keys()):
                        try:
                            import os, signal
                            os.kill(pid, signal.SIGKILL)
                        except Exception:
                            pass
                    return CandidateSignal()
        except Exception as exc:
            logger.error("TLS failed: %s", exc)
            return CandidateSignal()

    if not hasattr(results, "period") or np.isnan(results.period):
        logger.warning("TLS returned NaN period.")
        return CandidateSignal()

    # Compute odd/even depths and secondary eclipse
    odd_depth, even_depth = _odd_even_depths(t, f, results.period, results.T0, results.duration)
    sec_depth = _secondary_depth(t, f, results.period, results.T0, results.duration)

    depth_frac = float(results.depth) if hasattr(results, "depth") else np.nan
    depth_ppm = depth_frac * 1e6 if not np.isnan(depth_frac) else np.nan
    rp_rs = np.sqrt(depth_frac) if not np.isnan(depth_frac) and depth_frac > 0 else np.nan

    candidate = CandidateSignal(
        period=float(results.period),
        period_err=float(results.period_uncertainty) if hasattr(results, "period_uncertainty") else np.nan,
        t0=float(results.T0),
        duration=float(results.duration) * 24.0,   # days → hours
        depth=depth_frac,
        depth_ppm=depth_ppm,
        snr=float(results.snr) if hasattr(results, "snr") else np.nan,
        sde=float(results.SDE) if hasattr(results, "SDE") else np.nan,
        power_spectrum=(results.periods, results.power),
        method="TLS",
        in_transit_mask=np.array(results.in_transit_mask) if hasattr(results, "in_transit_mask") else None,
        transit_times=list(results.transit_times) if hasattr(results, "transit_times") else [],
        odd_depth=odd_depth,
        even_depth=even_depth,
        secondary_depth=sec_depth,
        rp_rs=rp_rs,
    )
    logger.info(
        "TLS: period=%.4f d, depth=%.0f ppm, duration=%.2f h, SDE=%.2f, SNR=%.2f.",
        candidate.period, candidate.depth_ppm, candidate.duration,
        candidate.sde, candidate.snr,
    )
    return candidate


# ---------------------------------------------------------------------------
# BLS implementation
# ---------------------------------------------------------------------------

def _run_bls(
    lc: LightCurve,
    period_min: float,
    period_max: float,
    n_transit_min: int,
    n_threads: int = _N_THREADS,
) -> CandidateSignal:
    """Run astropy BLS and parse results into CandidateSignal."""
    try:
        from astropy.timeseries import BoxLeastSquares
        import astropy.units as u
    except ImportError:
        logger.error("astropy not installed.")
        return CandidateSignal()

    t = _arr(lc.time)
    f = _arr(lc.flux)
    fe = _arr(lc.flux_err) if lc.flux_err is not None else np.full_like(f, np.nanstd(f))

    mask = np.isfinite(t) & np.isfinite(f) & np.isfinite(fe)
    t, f, fe = t[mask], f[mask], fe[mask]

    # Downsample large light curves before BLS (critical for multi-sector data)
    t, f, fe = _downsample(t, f, fe, _MAX_CADENCES_FOR_SEARCH)

    try:
        bls = BoxLeastSquares(t * u.day, f, dy=fe)
        period_max_safe = min(period_max, np.ptp(t) / n_transit_min)
        
        # Optimize frequency grid resolution to prevent excessively fine grid on long baselines.
        # Target a maximum of 100,000 periods to run in a few seconds.
        T = np.ptp(t)
        min_duration = 0.16
        target_periods = 100_000
        freq_factor_needed = (1.0 / period_min - 1.0 / period_max_safe) * (T ** 2) / (min_duration * target_periods)
        frequency_factor = max(5.0, freq_factor_needed)
        
        logger.info(
            "Running BLS: T=%.1f d, searching periods from %.2f to %.2f d using frequency_factor=%.2f",
            T, period_min, period_max_safe, frequency_factor
        )
        
        periodogram = bls.autopower(
            min_duration,
            minimum_period=period_min,
            maximum_period=period_max_safe,
            objective="snr",
            frequency_factor=frequency_factor,
        )
    except Exception as exc:
        logger.error("BLS failed: %s", exc)
        return CandidateSignal()

    best_idx = np.argmax(periodogram.power)
    best_period = float(periodogram.period[best_idx].value)
    stats = bls.compute_stats(
        periodogram.period[best_idx],
        periodogram.duration[best_idx],
        periodogram.transit_time[best_idx],
    )

    depth_frac = float(stats["depth"][0])
    depth_ppm = depth_frac * 1e6
    t0 = float(periodogram.transit_time[best_idx].value)
    duration_days = float(periodogram.duration[best_idx].value)

    snr_val = float(periodogram.power[best_idx])
    rp_rs = np.sqrt(depth_frac) if depth_frac > 0 else np.nan

    odd_depth, even_depth = _odd_even_depths(t, f, best_period, t0, duration_days)
    sec_depth = _secondary_depth(t, f, best_period, t0, duration_days)

    candidate = CandidateSignal(
        period=best_period,
        period_err=np.nan,
        t0=t0,
        duration=duration_days * 24.0,
        depth=depth_frac,
        depth_ppm=depth_ppm,
        snr=snr_val,
        sde=np.nan,
        power_spectrum=(periodogram.period.value, periodogram.power),
        method="BLS",
        transit_times=[],
        odd_depth=odd_depth,
        even_depth=even_depth,
        secondary_depth=sec_depth,
        rp_rs=rp_rs,
    )
    logger.info(
        "BLS: period=%.4f d, depth=%.0f ppm, duration=%.2f h, SNR=%.2f.",
        candidate.period, candidate.depth_ppm, candidate.duration, candidate.snr,
    )
    return candidate


# ---------------------------------------------------------------------------
# Diagnostic helpers
# ---------------------------------------------------------------------------

def _phase_fold(t: np.ndarray, period: float, t0: float) -> np.ndarray:
    """Return phases in [-0.5, 0.5)."""
    phase = ((t - t0) % period) / period
    phase[phase > 0.5] -= 1.0
    return phase


def _odd_even_depths(
    t: np.ndarray, f: np.ndarray,
    period: float, t0: float, duration_days: float,
) -> tuple[float, float]:
    """
    Compute average transit depth for odd and even transits separately.
    A large odd-even depth difference suggests an eclipsing binary.
    """
    half = duration_days / 2.0
    odd_depths: list[float] = []
    even_depths: list[float] = []

    n_transit = max(1, int(np.ptp(t) / period))
    for k in range(n_transit):
        tmid = t0 + k * period
        in_win = np.abs(t - tmid) <= half
        if in_win.sum() < 3:
            continue
        d = 1.0 - float(np.nanmedian(f[in_win]))
        if k % 2 == 0:
            even_depths.append(d)
        else:
            odd_depths.append(d)

    odd = float(np.nanmean(odd_depths)) if odd_depths else np.nan
    even = float(np.nanmean(even_depths)) if even_depths else np.nan
    return odd, even


def _secondary_depth(
    t: np.ndarray, f: np.ndarray,
    period: float, t0: float, duration_days: float,
) -> float:
    """
    Estimate secondary eclipse depth at phase 0.5 (half-period offset).
    A deep secondary eclipse indicates an eclipsing binary.
    """
    t_secondary = t0 + period / 2.0
    half = duration_days / 2.0
    in_sec = np.abs(((t - t_secondary) % period), ) <= half

    # Handle wrap-around
    phase = _phase_fold(t, period, t_secondary)
    in_sec = np.abs(phase) <= (half / period)

    if in_sec.sum() < 3:
        return np.nan
    return 1.0 - float(np.nanmedian(f[in_sec]))
