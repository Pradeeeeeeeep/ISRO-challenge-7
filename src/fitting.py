"""
src/fitting.py
==============
Transit model fitting using the batman Mandel-Agol algorithm,
with optional MCMC posterior sampling via emcee.

Classes
-------
FitResult
    Dataclass holding all fitted transit parameters and uncertainties.

Functions
---------
fit_transit_model(lc, candidate, method)
    Fit a Mandel-Agol transit model and return a FitResult.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import minimize, differential_evolution
from lightkurve import LightCurve
from .preprocessing import _arr

from .detection import CandidateSignal, _phase_fold

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class FitResult:
    """
    Fitted Mandel-Agol transit model parameters.

    Attributes
    ----------
    period : float         Orbital period [days] (fixed from TLS/BLS).
    t0 : float             Reference mid-transit time [BTJD].
    rp_rs : float          Planet-to-star radius ratio.
    a_rs : float           Semi-major axis in units of stellar radii.
    inc : float            Orbital inclination [degrees].
    u1, u2 : float         Quadratic limb-darkening coefficients.
    ecc : float            Orbital eccentricity (typically fixed = 0).
    omega : float          Argument of periastron [degrees].
    depth_fitted : float   Transit depth from the fitted model.
    duration_hrs : float   Transit duration [hours].
    chi2 : float           Reduced chi-squared of the MAP fit.
    method : str           ``"MAP"`` or ``"MCMC"``.
    rp_rs_err : float      1-σ uncertainty on rp_rs (MCMC only).
    t0_err : float         1-σ uncertainty on t0 (MCMC only).
    model_flux : np.ndarray  Fitted model flux over the phase-folded grid.
    model_phase : np.ndarray Phase array corresponding to model_flux.
    """
    period: float = np.nan
    t0: float = np.nan
    rp_rs: float = np.nan
    a_rs: float = np.nan
    inc: float = np.nan
    u1: float = 0.4
    u2: float = 0.2
    ecc: float = 0.0
    omega: float = 90.0
    depth_fitted: float = np.nan
    duration_hrs: float = np.nan
    chi2: float = np.nan
    method: str = "NONE"
    rp_rs_err: float = np.nan
    t0_err: float = np.nan
    model_flux: np.ndarray = field(default_factory=lambda: np.array([]))
    model_phase: np.ndarray = field(default_factory=lambda: np.array([]))

    def to_dict(self) -> dict:
        return {
            "period": self._fmt(self.period),
            "t0": self._fmt(self.t0),
            "rp_rs": self._fmt(self.rp_rs),
            "rp_rs_err": self._fmt(self.rp_rs_err),
            "a_rs": self._fmt(self.a_rs),
            "inc_deg": self._fmt(self.inc),
            "u1": self._fmt(self.u1),
            "u2": self._fmt(self.u2),
            "depth_fitted": self._fmt(self.depth_fitted),
            "duration_hrs": self._fmt(self.duration_hrs),
            "chi2_reduced": self._fmt(self.chi2),
            "method": self.method,
        }

    @staticmethod
    def _fmt(v):
        return round(float(v), 6) if np.isfinite(float(v) if v is not None else np.nan) else None


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------

def fit_transit_model(
    lc: LightCurve,
    candidate: CandidateSignal,
    method: str = "MAP",
    n_walkers: int = 32,
    n_steps: int = 500,
    burn_in: int = 100,
) -> FitResult:
    """
    Fit a Mandel-Agol transit model to a phase-folded light curve.

    Parameters
    ----------
    lc : LightCurve
        Preprocessed, normalised light curve.
    candidate : CandidateSignal
        Transit candidate from ``detect_signal()``.
    method : str
        ``"MAP"``  — fast maximum a posteriori via scipy.optimize.
        ``"MCMC"`` — full posterior sampling with emcee (slow; ~minutes).
        ``"auto"`` — MAP always; MCMC only if MAP succeeds.
    n_walkers, n_steps, burn_in : int
        MCMC hyperparameters (used only when method includes MCMC).

    Returns
    -------
    FitResult
    """
    try:
        import batman  # type: ignore
    except ImportError:
        logger.error("batman-package not installed. pip install batman-package")
        return FitResult()

    if not candidate.is_valid():
        logger.warning("Invalid candidate; skipping transit model fit.")
        return FitResult()

    t = _arr(lc.time)
    f = _arr(lc.flux)
    fe = _arr(lc.flux_err) if lc.flux_err is not None else np.full_like(f, np.nanstd(f))
    mask = np.isfinite(t) & np.isfinite(f) & np.isfinite(fe)
    t, f, fe = t[mask], f[mask], fe[mask]

    period = candidate.period
    t0_init = candidate.t0
    dur_days = candidate.duration / 24.0          # hours → days
    depth = max(candidate.depth, 1e-6)             # avoid sqrt of negative
    rp_rs_init = np.clip(np.sqrt(depth), 0.01, 0.5)

    # Semi-major axis estimate via Kepler's third law (assumes solar-like star)
    a_rs_init = _estimate_a_rs(period)
    inc_init = _estimate_inclination(a_rs_init, rp_rs_init, dur_days, period)

    # Phase-fold to ±3× duration for the fit
    phase = _phase_fold(t, period, t0_init)
    half_win = 3.0 * dur_days / period
    in_win = np.abs(phase) < half_win
    ph_win = phase[in_win]
    f_win = f[in_win]
    fe_win = fe[in_win]
    t_win = ph_win * period + t0_init  # pseudo-time for batman

    if len(t_win) < 10:
        logger.warning("Too few in-transit points for fitting (%d).", len(t_win))
        return FitResult(period=period, t0=t0_init, method="FAIL")

    # Build batman parameter object
    params = batman.TransitParams()
    params.per = period
    params.t0 = t0_init
    params.ecc = 0.0
    params.w = 90.0
    params.limb_dark = "quadratic"
    params.u = [0.4, 0.2]   # will be refined

    def make_model_flux(rp_rs, a_rs, inc, t0_offset, u1, u2) -> np.ndarray:
        p = batman.TransitParams()
        p.per = period
        p.t0 = t0_init + t0_offset
        p.rp = float(np.clip(rp_rs, 0.001, 0.8))
        p.a = float(np.clip(a_rs, 1.0, 200.0))
        p.inc = float(np.clip(inc, 60.0, 90.0))
        p.ecc = 0.0
        p.w = 90.0
        p.limb_dark = "quadratic"
        p.u = [float(np.clip(u1, 0.0, 1.0)), float(np.clip(u2, 0.0, 1.0))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = batman.TransitModel(p, t_win)
            return m.light_curve(p)

    def neg_log_likelihood(theta) -> float:
        rp_rs, a_rs, inc, dt0, u1, u2 = theta
        try:
            model = make_model_flux(rp_rs, a_rs, inc, dt0, u1, u2)
            res = (f_win - model) / fe_win
            return 0.5 * float(np.sum(res ** 2))
        except Exception:
            return 1e10

    # ── MAP optimisation ───────────────────────────────────────────────────
    x0 = [rp_rs_init, a_rs_init, inc_init, 0.0, 0.4, 0.2]
    bounds = [
        (0.001, 0.8),   # rp_rs
        (1.0, 200.0),   # a_rs
        (60.0, 90.0),   # inc
        (-dur_days, dur_days),  # t0 offset
        (0.0, 1.0),     # u1
        (0.0, 1.0),     # u2
    ]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            opt_result = minimize(
                neg_log_likelihood,
                x0,
                method="Nelder-Mead",
                bounds=bounds,
                options={"maxiter": 5000, "xatol": 1e-5, "fatol": 1e-6},
            )
            if not opt_result.success:
                # Try differential evolution as robust fallback
                opt_result = differential_evolution(
                    neg_log_likelihood, bounds=bounds, seed=42, maxiter=1000, tol=1e-5
                )

        rp_rs_fit, a_rs_fit, inc_fit, dt0_fit, u1_fit, u2_fit = opt_result.x
    except Exception as exc:
        logger.error("MAP optimisation failed: %s", exc)
        return FitResult(period=period, t0=t0_init, method="FAIL")

    t0_fit = t0_init + dt0_fit
    model_fit = make_model_flux(rp_rs_fit, a_rs_fit, inc_fit, dt0_fit, u1_fit, u2_fit)
    chi2 = float(np.sum(((f_win - model_fit) / fe_win) ** 2) / max(len(f_win) - 6, 1))

    # Model flux over a finely sampled phase grid for plotting
    ph_grid = np.linspace(-half_win, half_win, 500)
    t_grid = ph_grid * period + t0_fit
    try:
        params_plot = batman.TransitParams()
        params_plot.per = period
        params_plot.t0 = t0_fit
        params_plot.rp = float(np.clip(rp_rs_fit, 0.001, 0.8))
        params_plot.a = float(np.clip(a_rs_fit, 1.0, 200.0))
        params_plot.inc = float(np.clip(inc_fit, 60.0, 90.0))
        params_plot.ecc = 0.0
        params_plot.w = 90.0
        params_plot.limb_dark = "quadratic"
        params_plot.u = [float(u1_fit), float(u2_fit)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m_plot = batman.TransitModel(params_plot, t_grid)
            model_flux_grid = m_plot.light_curve(params_plot)
    except Exception:
        model_flux_grid = np.ones_like(ph_grid)

    depth_fitted = float(1.0 - np.nanmin(model_flux_grid))
    duration_hrs = _estimate_duration(rp_rs_fit, a_rs_fit, inc_fit, period) * 24.0

    result = FitResult(
        period=period,
        t0=t0_fit,
        rp_rs=float(rp_rs_fit),
        a_rs=float(a_rs_fit),
        inc=float(inc_fit),
        u1=float(u1_fit),
        u2=float(u2_fit),
        depth_fitted=depth_fitted,
        duration_hrs=duration_hrs,
        chi2=chi2,
        method="MAP",
        model_flux=model_flux_grid,
        model_phase=ph_grid,
    )

    logger.info(
        "MAP fit: rp/rs=%.4f, a/rs=%.2f, inc=%.2f°, t0=%.6f, χ²_r=%.3f.",
        rp_rs_fit, a_rs_fit, inc_fit, t0_fit, chi2,
    )

    # ── Optional MCMC ─────────────────────────────────────────────────────
    if method.upper() in ("MCMC", "AUTO"):
        result = _run_mcmc(
            result, neg_log_likelihood, opt_result.x,
            bounds, n_walkers, n_steps, burn_in,
        )

    return result


# ---------------------------------------------------------------------------
# MCMC
# ---------------------------------------------------------------------------

def _run_mcmc(
    map_result: FitResult,
    log_likelihood_fn,
    x0: np.ndarray,
    bounds: list,
    n_walkers: int,
    n_steps: int,
    burn_in: int,
) -> FitResult:
    """Run emcee MCMC around the MAP solution to obtain posterior uncertainties."""
    try:
        import emcee  # type: ignore
    except ImportError:
        logger.warning("emcee not installed; skipping MCMC. pip install emcee")
        return map_result

    ndim = len(x0)
    p0 = x0 + 1e-4 * np.random.randn(n_walkers, ndim)

    # Clip walkers to bounds
    lows = np.array([b[0] for b in bounds])
    highs = np.array([b[1] for b in bounds])
    p0 = np.clip(p0, lows, highs)

    def log_prob(theta):
        if np.any(theta < lows) or np.any(theta > highs):
            return -np.inf
        return -log_likelihood_fn(theta)

    try:
        sampler = emcee.EnsembleSampler(n_walkers, ndim, log_prob)
        sampler.run_mcmc(p0, n_steps, progress=False)
        flat_samples = sampler.get_chain(discard=burn_in, flat=True)

        # Parameter indices: 0=rp_rs, 1=a_rs, 2=inc, 3=dt0, 4=u1, 5=u2
        map_result.rp_rs = float(np.median(flat_samples[:, 0]))
        map_result.rp_rs_err = float(np.std(flat_samples[:, 0]))
        map_result.t0 = map_result.t0 + float(np.median(flat_samples[:, 3]))
        map_result.t0_err = float(np.std(flat_samples[:, 3]))
        map_result.method = "MCMC"
        logger.info(
            "MCMC: rp/rs=%.4f±%.4f, t0_err=%.6f d.",
            map_result.rp_rs, map_result.rp_rs_err, map_result.t0_err,
        )
    except Exception as exc:
        logger.error("MCMC sampling failed: %s", exc)

    return map_result


# ---------------------------------------------------------------------------
# Physical helpers
# ---------------------------------------------------------------------------

def _estimate_a_rs(period_days: float, rho_star: float = 1.41) -> float:
    """
    Estimate a/R* from Kepler's third law (solar-density default).
    rho_star in g/cm³.
    """
    G = 6.674e-8          # cgs
    rho_si = rho_star * 1e3  # kg/m³
    # a³ = G * M* / (4π²) * P²; using ρ_⊙ as proxy for M*/R*³
    P_s = period_days * 86400.0
    a_rs = ((G * rho_si * P_s**2) / (3.0 * np.pi)) ** (1.0 / 3.0)
    return float(np.clip(a_rs, 2.0, 200.0))


def _estimate_inclination(
    a_rs: float, rp_rs: float, dur_days: float, period: float
) -> float:
    """
    Estimate orbital inclination from the transit duration formula.
    Falls back to 88° if the geometry is inconsistent.
    """
    try:
        sin_i = np.sqrt(
            ((1 + rp_rs) ** 2 - (dur_days * np.pi / period / a_rs * a_rs) ** 2)
            / (a_rs ** 2 - 0.0)
        )
        if np.isfinite(sin_i) and 0 < sin_i <= 1:
            return float(np.degrees(np.arcsin(sin_i)))
    except Exception:
        pass
    return 88.0


def _estimate_duration(rp_rs: float, a_rs: float, inc_deg: float, period: float) -> float:
    """Compute transit duration [days] from Mandel-Agol geometry."""
    inc = np.radians(inc_deg)
    b = a_rs * np.cos(inc)   # impact parameter
    arg = (1 + rp_rs) ** 2 - b ** 2
    if arg < 0:
        return 0.1
    dur = period / np.pi * np.arcsin(np.sqrt(arg) / (a_rs * np.sin(inc) + 1e-10))
    return float(np.clip(dur, 1e-4, period / 2.0))
