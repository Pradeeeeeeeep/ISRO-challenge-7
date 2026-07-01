"""
src/visualization.py
====================
Publication-quality and interactive visualisation of pipeline results.

Functions
---------
visualize_result(lc, candidate, classification, fit_result, save_path)
    Render a 2-panel matplotlib figure (raw LC + phase-folded + batman fit),
    annotated with classification metadata.  Returns a plotly interactive
    figure for the Streamlit dashboard.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend safe for multiprocessing
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from lightkurve import LightCurve
from .preprocessing import _arr

from .detection import CandidateSignal, _phase_fold
from .fitting import FitResult
from .classifier import LABEL_MAP, LABEL_COLORS

logger = logging.getLogger(__name__)

# ── Style constants ──────────────────────────────────────────────────────────
_DARK_BG = "#0d1117"
_PANEL_BG = "#161b22"
_TEXT = "#e6edf3"
_ACCENT = "#58a6ff"
_GRID = "#30363d"
_TRANSIT_COLOR = "#f78166"

_LABEL_ICON = {
    "planet_transit": "🪐",
    "eclipsing_binary": "⭐",
    "blend": "🌫️",
    "stellar_variability": "🌊",
    "noise": "📡",
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def visualize_result(
    lc: LightCurve,
    candidate: CandidateSignal,
    classification: str,
    probabilities: dict[str, float],
    fit_result: Optional[FitResult] = None,
    save_path: Optional[str | Path] = None,
    tic_id: Optional[int] = None,
) -> go.Figure:
    """
    Produce a 2-panel figure: raw light curve and phase-folded transit.

    Parameters
    ----------
    lc : LightCurve
        Preprocessed light curve.
    candidate : CandidateSignal
        Detected transit candidate.
    classification : str
        Predicted label from ``classify_signal()``.
    probabilities : dict[str, float]
        Class probabilities from ``classify_signal()``.
    fit_result : FitResult, optional
        Fitted Mandel-Agol model; if provided, overlaid on panel 2.
    save_path : str or Path, optional
        If given, save the matplotlib figure as a PNG at this path.
    tic_id : int, optional
        TIC ID for annotation.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly figure for Streamlit.
    """
    # ── Matplotlib static figure ────────────────────────────────────────────
    _make_matplotlib_figure(
        lc, candidate, classification, probabilities, fit_result, save_path, tic_id
    )

    # ── Plotly interactive figure ───────────────────────────────────────────
    fig = _make_plotly_figure(
        lc, candidate, classification, probabilities, fit_result, tic_id
    )
    return fig


# ---------------------------------------------------------------------------
# Matplotlib figure
# ---------------------------------------------------------------------------

def _make_matplotlib_figure(
    lc, candidate, classification, probabilities, fit_result, save_path, tic_id
):
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(16, 10), facecolor=_DARK_BG)
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.07, right=0.97, top=0.88, bottom=0.08,
        hspace=0.42, wspace=0.32,
        width_ratios=[2.5, 1],
    )

    ax_raw = fig.add_subplot(gs[0, 0])     # top-left: raw LC
    ax_fold = fig.add_subplot(gs[1, 0])    # bottom-left: phase-folded
    ax_info = fig.add_subplot(gs[:, 1])    # right: classification card

    _plot_raw_lc(ax_raw, lc, candidate, tic_id)
    _plot_phase_folded(ax_fold, lc, candidate, fit_result)
    _plot_info_card(ax_info, classification, probabilities, candidate, fit_result)

    # ── Title ────────────────────────────────────────────────────────────────
    icon = _LABEL_ICON.get(classification, "")
    color = LABEL_COLORS.get(classification, _ACCENT)
    title = f"TIC {tic_id} — " if tic_id else ""
    fig.suptitle(
        f"{title}Exoplanet Transit Detection Pipeline  {icon} {classification.replace('_', ' ').title()}",
        fontsize=15, color=_TEXT, fontweight="bold", y=0.96,
    )
    _style_ax(ax_raw)
    _style_ax(ax_fold)

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=_DARK_BG)
        logger.info("Plot saved to %s", save_path)

    plt.close(fig)


def _plot_raw_lc(ax, lc, candidate, tic_id):
    t = _arr(lc.time)
    f = _arr(lc.flux)
    fe = _arr(lc.flux_err) if lc.flux_err is not None else np.zeros_like(f)

    ax.errorbar(t, f, yerr=fe, fmt=".", markersize=1.5, alpha=0.4,
                color="#8b949e", ecolor="#444c56", elinewidth=0.5, label="TESS flux")

    # Overplot in-transit points
    if candidate.is_valid() and candidate.in_transit_mask is not None:
        mask = candidate.in_transit_mask
        if len(mask) == len(t):
            ax.scatter(t[mask], f[mask], s=8, color=_TRANSIT_COLOR,
                       zorder=5, label="In-transit")

    # Mark transit times
    if candidate.is_valid():
        for tt in candidate.transit_times[:20]:
            ax.axvline(tt, color=_TRANSIT_COLOR, alpha=0.3, lw=0.8, ls="--")

    ax.set_xlabel("Time [BTJD]", fontsize=10, color=_TEXT)
    ax.set_ylabel("Normalised Flux", fontsize=10, color=_TEXT)
    ax.set_title("Raw TESS Light Curve", fontsize=11, color=_TEXT, pad=6)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.3)

    if candidate.is_valid():
        period_str = f"P = {candidate.period:.4f} d"
        depth_str = f"depth = {candidate.depth_ppm:.0f} ppm"
        ax.text(0.02, 0.04, f"{period_str}   {depth_str}",
                transform=ax.transAxes, fontsize=8, color=_ACCENT,
                bbox=dict(boxstyle="round,pad=0.3", fc=_PANEL_BG, ec=_ACCENT, alpha=0.7))


def _plot_phase_folded(ax, lc, candidate, fit_result):
    if not candidate.is_valid():
        ax.text(0.5, 0.5, "No valid signal detected",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=12, color=_TEXT)
        ax.set_title("Phase-Folded Transit", fontsize=11, color=_TEXT)
        return

    t = _arr(lc.time)
    f = _arr(lc.flux)
    fe = _arr(lc.flux_err) if lc.flux_err is not None else np.zeros_like(f)
    mask = np.isfinite(t) & np.isfinite(f)
    t, f, fe = t[mask], f[mask], fe[mask]

    period = candidate.period
    t0 = candidate.t0
    dur_days = candidate.duration / 24.0

    phase = _phase_fold(t, period, t0)

    # Restrict view to ±5 transit durations
    view = np.abs(phase) < 5 * dur_days / period
    ax.errorbar(
        phase[view] * period * 24,    # hours
        f[view], yerr=fe[view],
        fmt=".", markersize=2, alpha=0.4, color="#8b949e",
        ecolor="#444c56", elinewidth=0.5, label="Phase-folded",
    )

    # Binned light curve
    ph_bin, f_bin, fe_bin = _bin_phase(phase[view], f[view], fe[view], n_bins=60)
    ax.errorbar(
        ph_bin * period * 24, f_bin, yerr=fe_bin,
        fmt="o", color=_ACCENT, markersize=4, elinewidth=1.2,
        capsize=2, zorder=6, label="Binned",
    )

    # Batman model overlay
    if fit_result and len(fit_result.model_flux) > 0:
        ph_model = fit_result.model_phase
        fl_model = fit_result.model_flux
        in_view = np.abs(ph_model) < 5 * dur_days / period
        ax.plot(
            ph_model[in_view] * period * 24,
            fl_model[in_view],
            color="#ff7b54", lw=2.0, zorder=8, label="Batman fit",
        )

    # Mark transit window
    ax.axvspan(
        -dur_days / 2 * 24, dur_days / 2 * 24,
        alpha=0.06, color=_TRANSIT_COLOR, label="Transit window",
    )
    ax.axhline(1.0, color=_GRID, lw=0.8, ls="--", alpha=0.5)

    ax.set_xlabel("Phase × Period [hours]", fontsize=10, color=_TEXT)
    ax.set_ylabel("Normalised Flux", fontsize=10, color=_TEXT)
    ax.set_title(
        f"Phase-Folded Transit  (P = {period:.4f} d)",
        fontsize=11, color=_TEXT, pad=6,
    )
    ax.legend(fontsize=8, loc="upper right", framealpha=0.3)


def _plot_info_card(ax, classification, probabilities, candidate, fit_result):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    color = LABEL_COLORS.get(classification, _ACCENT)
    icon = _LABEL_ICON.get(classification, "")
    confidence = probabilities.get(classification, 0.0) * 100

    # ── Header ───────────────────────────────────────────────────────────────
    ax.text(0.5, 0.96, f"{icon}  Classification", ha="center", fontsize=13,
            color=_TEXT, fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.88, classification.replace("_", "\n").title(), ha="center",
            fontsize=16, color=color, fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.81, f"Confidence:  {confidence:.1f}%", ha="center",
            fontsize=12, color=_TEXT, transform=ax.transAxes)

    # ── Confidence bar ────────────────────────────────────────────────────────
    bar_y = 0.77
    ax.add_patch(plt.Rectangle((0.05, bar_y - 0.015), 0.9, 0.025,
                                facecolor=_GRID, transform=ax.transAxes, zorder=2))
    ax.add_patch(plt.Rectangle((0.05, bar_y - 0.015), 0.9 * confidence / 100, 0.025,
                                facecolor=color, transform=ax.transAxes, zorder=3))

    # ── Probability breakdown ─────────────────────────────────────────────────
    ax.text(0.5, 0.72, "Class Probabilities", ha="center", fontsize=10,
            color="#8b949e", transform=ax.transAxes)
    y_pos = 0.68
    for label, prob in sorted(probabilities.items(), key=lambda x: -x[1]):
        bar_color = LABEL_COLORS.get(label, _GRID)
        ax.add_patch(plt.Rectangle((0.05, y_pos - 0.012), 0.9 * prob, 0.018,
                                    facecolor=bar_color, alpha=0.7,
                                    transform=ax.transAxes, zorder=3))
        ax.text(0.05, y_pos - 0.014 + 0.022, f"{label.replace('_', ' ')[:20]}",
                fontsize=7.5, color=_TEXT, transform=ax.transAxes)
        ax.text(0.95, y_pos - 0.014 + 0.022, f"{prob*100:.1f}%",
                fontsize=7.5, color=_TEXT, ha="right", transform=ax.transAxes)
        y_pos -= 0.07

    # ── Signal parameters ─────────────────────────────────────────────────────
    y_pos -= 0.02
    # Draw a horizontal divider line using axes coordinates (axhline no longer
    # accepts transform= in matplotlib >= 3.9)
    ax.plot([0.05, 0.95], [y_pos, y_pos], color=_GRID, lw=0.8,
            transform=ax.transAxes, clip_on=False)
    y_pos -= 0.04


    ax.text(0.5, y_pos, "Signal Parameters", ha="center", fontsize=10,
            color="#8b949e", transform=ax.transAxes)
    y_pos -= 0.06

    params = []
    if candidate.is_valid():
        params += [
            ("Period", f"{candidate.period:.4f} d"),
            ("Duration", f"{candidate.duration:.2f} h"),
            ("Depth", f"{candidate.depth_ppm:.0f} ppm"),
            ("SNR", f"{candidate.snr:.1f}"),
            ("SDE", f"{candidate.sde:.1f}" if np.isfinite(candidate.sde) else "—"),
        ]
    if fit_result and np.isfinite(fit_result.rp_rs):
        err_str = f" ± {fit_result.rp_rs_err:.4f}" if np.isfinite(fit_result.rp_rs_err) else ""
        params += [
            ("Rp/Rs", f"{fit_result.rp_rs:.4f}{err_str}"),
            ("a/Rs", f"{fit_result.a_rs:.2f}"),
            ("Inc", f"{fit_result.inc:.2f}°"),
            ("χ²_r", f"{fit_result.chi2:.3f}"),
        ]

    for pname, pval in params:
        ax.text(0.08, y_pos, pname, fontsize=8.5, color="#8b949e", transform=ax.transAxes)
        ax.text(0.92, y_pos, pval, fontsize=8.5, color=_TEXT, ha="right", transform=ax.transAxes)
        y_pos -= 0.055

    # ── Method badge ──────────────────────────────────────────────────────────
    if candidate.is_valid():
        method_text = f"Detection: {candidate.method}"
        ax.text(0.5, 0.02, method_text, ha="center", fontsize=8,
                color="#8b949e", transform=ax.transAxes,
                style="italic")


def _style_ax(ax):
    ax.set_facecolor(_PANEL_BG)
    ax.tick_params(colors=_TEXT, labelsize=8.5)
    ax.spines["bottom"].set_color(_GRID)
    ax.spines["left"].set_color(_GRID)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.label.set_color(_TEXT)
    ax.yaxis.label.set_color(_TEXT)


# ---------------------------------------------------------------------------
# Plotly figure
# ---------------------------------------------------------------------------

def _make_plotly_figure(lc, candidate, classification, probabilities, fit_result, tic_id) -> go.Figure:
    t = _arr(lc.time)
    f = _arr(lc.flux)
    fe = _arr(lc.flux_err) if lc.flux_err is not None else np.zeros_like(f)
    mask = np.isfinite(t) & np.isfinite(f)
    t, f, fe = t[mask], f[mask], fe[mask]

    color = LABEL_COLORS.get(classification, _ACCENT)

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=[
            f"Raw TESS Light Curve — TIC {tic_id or '?'}",
            f"Phase-Folded Transit  (P = {candidate.period:.4f} d)" if candidate.is_valid() else "Phase-Folded Transit",
        ],
        vertical_spacing=0.14,
        row_heights=[0.5, 0.5],
    )

    # ── Panel 1: Raw LC ───────────────────────────────────────────────────────
    fig.add_trace(
        go.Scattergl(
            x=t, y=f,
            mode="markers",
            marker=dict(size=2, color="#8b949e", opacity=0.5),
            error_y=dict(array=fe, visible=True, color="#444c56", thickness=0.5, width=0),
            name="TESS flux",
            hovertemplate="Time: %{x:.4f}<br>Flux: %{y:.5f}<extra></extra>",
        ),
        row=1, col=1,
    )

    if candidate.is_valid() and candidate.in_transit_mask is not None:
        m = candidate.in_transit_mask
        if len(m) == len(t):
            fig.add_trace(
                go.Scattergl(
                    x=t[m], y=f[m], mode="markers",
                    marker=dict(size=5, color=_TRANSIT_COLOR),
                    name="In-transit",
                    hovertemplate="In-transit<br>Time: %{x:.4f}<br>Flux: %{y:.5f}<extra></extra>",
                ),
                row=1, col=1,
            )

    # ── Panel 2: Phase-folded ─────────────────────────────────────────────────
    if candidate.is_valid():
        period = candidate.period
        t0 = candidate.t0
        dur_days = candidate.duration / 24.0

        phase = _phase_fold(t, period, t0)
        view = np.abs(phase) < 5 * dur_days / period

        fig.add_trace(
            go.Scattergl(
                x=(phase[view] * period * 24).tolist(),
                y=f[view].tolist(),
                mode="markers",
                marker=dict(size=2, color="#8b949e", opacity=0.4),
                name="Phase-folded",
                hovertemplate="Phase×P: %{x:.3f} h<br>Flux: %{y:.5f}<extra></extra>",
            ),
            row=2, col=1,
        )

        # Binned
        ph_bin, f_bin, fe_bin = _bin_phase(phase[view], f[view], fe[view], n_bins=60)
        fig.add_trace(
            go.Scatter(
                x=(ph_bin * period * 24).tolist(), y=f_bin.tolist(),
                error_y=dict(array=fe_bin.tolist(), visible=True),
                mode="markers",
                marker=dict(size=6, color=_ACCENT),
                name="Binned",
                hovertemplate="Binned: %{x:.3f} h<br>Flux: %{y:.5f}<extra></extra>",
            ),
            row=2, col=1,
        )

        # Batman model
        if fit_result and len(fit_result.model_flux) > 0:
            ph_m = fit_result.model_phase
            fl_m = fit_result.model_flux
            in_v = np.abs(ph_m) < 5 * dur_days / period
            fig.add_trace(
                go.Scatter(
                    x=(ph_m[in_v] * period * 24).tolist(),
                    y=fl_m[in_v].tolist(),
                    mode="lines",
                    line=dict(color="#ff7b54", width=2.5),
                    name="Batman fit",
                ),
                row=2, col=1,
            )

    # ── Layout ────────────────────────────────────────────────────────────────
    confidence = probabilities.get(classification, 0.0) * 100
    icon = _LABEL_ICON.get(classification, "")

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=_DARK_BG,
        plot_bgcolor=_PANEL_BG,
        title=dict(
            text=(
                f"{icon} TIC {tic_id or '?'} — "
                f"<b style='color:{color}'>{classification.replace('_', ' ').title()}</b>"
                f"  ({confidence:.1f}% confidence)"
            ),
            font=dict(size=16, color=_TEXT),
        ),
        height=750,
        showlegend=True,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=_TEXT)),
        hoverlabel=dict(bgcolor=_PANEL_BG, font_color=_TEXT),
        xaxis=dict(gridcolor=_GRID, zerolinecolor=_GRID),
        yaxis=dict(gridcolor=_GRID, zerolinecolor=_GRID),
        xaxis2=dict(gridcolor=_GRID, zerolinecolor=_GRID, title_text="Phase × Period [hours]"),
        yaxis2=dict(gridcolor=_GRID, zerolinecolor=_GRID, title_text="Normalised Flux"),
    )
    fig.update_xaxes(title_text="Time [BTJD]", row=1, col=1)
    fig.update_yaxes(title_text="Normalised Flux", row=1, col=1)

    return fig


# ---------------------------------------------------------------------------
# Helper: phase-binning
# ---------------------------------------------------------------------------

def _bin_phase(
    phase: np.ndarray, flux: np.ndarray, flux_err: np.ndarray, n_bins: int = 60
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin phase-folded data into n_bins equal-width bins."""
    ph_edges = np.linspace(phase.min(), phase.max(), n_bins + 1)
    ph_centres = 0.5 * (ph_edges[:-1] + ph_edges[1:])
    f_bin = np.full(n_bins, np.nan)
    e_bin = np.full(n_bins, np.nan)

    for i in range(n_bins):
        mask = (phase >= ph_edges[i]) & (phase < ph_edges[i + 1])
        if mask.sum() < 1:
            continue
        w = 1.0 / np.maximum(flux_err[mask] ** 2, 1e-20)
        f_bin[i] = np.sum(w * flux[mask]) / np.sum(w)
        e_bin[i] = 1.0 / np.sqrt(np.sum(w))

    valid = np.isfinite(f_bin)
    return ph_centres[valid], f_bin[valid], e_bin[valid]


def plot_periodogram(candidate: CandidateSignal, tic_id: Optional[int] = None) -> go.Figure:
    """
    Interactive Plotly periodogram of TLS/BLS power vs. period.

    Parameters
    ----------
    candidate : CandidateSignal
        Must have non-None ``power_spectrum``.
    tic_id : int, optional

    Returns
    -------
    go.Figure
    """
    if candidate.power_spectrum is None:
        fig = go.Figure()
        fig.update_layout(title="No periodogram available.")
        return fig

    periods, power = candidate.power_spectrum

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=periods, y=power,
        mode="lines",
        line=dict(color=_ACCENT, width=1.2),
        name=f"{candidate.method} power",
    ))

    if candidate.is_valid():
        fig.add_vline(
            x=candidate.period, line_color=_TRANSIT_COLOR, line_width=2, line_dash="dash",
            annotation_text=f"P = {candidate.period:.4f} d",
            annotation_font_color=_TRANSIT_COLOR,
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=_DARK_BG,
        plot_bgcolor=_PANEL_BG,
        title=f"Periodogram — TIC {tic_id or '?'}  ({candidate.method})",
        xaxis_title="Period [days]",
        yaxis_title="Power / SDE",
        height=400,
    )
    return fig
