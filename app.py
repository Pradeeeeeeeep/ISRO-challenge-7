"""
app.py — Streamlit Interactive Demo Dashboard
==============================================
Provides a rich UI for the exoplanet transit detection pipeline:

  • TIC ID search box  →  "Run Pipeline" button
  • Real-time progress bar and step logs
  • Classification card with probability meters
  • Interactive Plotly light-curve + phase-folded panels
  • Periodogram viewer
  • Parameter summary table
  • Batch mode: process all catalog stars
"""

from __future__ import annotations

import io
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ── Ensure src/ is on the path when running from project root ───────────────
_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT))

from src.ingestion import load_catalog, fetch_light_curve
from src.preprocessing import preprocess, quality_metrics
from src.detection import detect_signal
from src.features import extract_features, FEATURE_NAMES, features_to_dict
from src.classifier import (
    classify_signal, load_model, LABEL_MAP, LABEL_COLORS,
    build_training_dataset, train_classifier,
)
from src.fitting import fit_transit_model
from src.visualization import visualize_result, plot_periodogram

# ── Paths ────────────────────────────────────────────────────────────────────
CATALOG_PATH = _ROOT / "data" / "tic_catalog.csv"
LABELS_PATH = _ROOT / "data" / "training_labels.csv"
MODEL_PATH = _ROOT / "models" / "classifier.joblib"
OUTPUT_DIR = _ROOT / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("app")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TESS Exoplanet Transit Pipeline",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: #e6edf3;
}
.stApp { background: #0d1117; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
    border-right: 1px solid #30363d;
}

/* ── Metric cards ── */
.metric-card {
    background: linear-gradient(135deg, #161b22 0%, #1c2128 100%);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 18px 20px;
    margin: 6px 0;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: #58a6ff; }
.metric-label { font-size: 11px; color: #8b949e; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 4px; }
.metric-value { font-size: 22px; font-weight: 700; color: #e6edf3; }
.metric-sub { font-size: 11px; color: #8b949e; margin-top: 2px; }

/* ── Classification badge ── */
.class-badge {
    display: inline-block;
    padding: 6px 18px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 15px;
    letter-spacing: 0.04em;
}

/* ── Pipeline step ── */
.step-card {
    background: #161b22;
    border-left: 3px solid #58a6ff;
    border-radius: 6px;
    padding: 10px 14px;
    margin: 4px 0;
    font-size: 13px;
}
.step-done { border-left-color: #00c9a7; }
.step-running { border-left-color: #ffa502; }
.step-error { border-left-color: #ff4757; }

/* ── Section header ── */
.section-header {
    font-size: 18px; font-weight: 600;
    color: #58a6ff;
    border-bottom: 1px solid #30363d;
    padding-bottom: 8px;
    margin: 24px 0 16px 0;
}

/* ── Progress bar override ── */
.stProgress > div > div { background: linear-gradient(90deg, #58a6ff, #00c9a7); }

/* ── Button ── */
.stButton > button {
    background: linear-gradient(135deg, #238636, #2ea043);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    font-size: 14px;
    padding: 10px 28px;
    transition: transform 0.15s, box-shadow 0.15s;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(46,160,67,0.4);
}

/* ── Monospace feature table ── */
.feat-table { font-family: 'JetBrains Mono', monospace; font-size: 12px; }
</style>
""", unsafe_allow_html=True)


# ===========================================================================
# ── SIDEBAR
# ===========================================================================

with st.sidebar:
    st.markdown("## 🪐 TESS Transit Pipeline")
    st.markdown("*ISRO Exoplanet Detection System*")
    st.markdown("---")

    mode = st.radio(
        "Mode",
        ["🔭 Single Star", "📊 Batch Run", "🤖 Train Model"],
        index=0,
    )

    st.markdown("---")
    st.markdown("**Pipeline Settings**")
    detection_method = st.selectbox("Detection Method", ["BLS", "auto", "TLS"], index=0,
                                     help="BLS = fast (recommended). TLS = slow on macOS, may hang.")
    fitting_method = st.selectbox("Fitting Method", ["MAP", "MCMC"])
    period_min = st.number_input("Min Period (days)", value=0.5, min_value=0.1)
    period_max = st.number_input("Max Period (days)", value=50.0, max_value=500.0)
    tmag_limit = st.slider("Tmag Limit (brightness)", 8.0, 15.0, 13.0, 0.5)

    st.markdown("---")
    st.markdown("**Classifier**")
    model_exists = MODEL_PATH.exists()
    if model_exists:
        st.success("✅ Trained model found")
    else:
        st.warning("⚠️ No model — will use heuristics")

    st.markdown("---")
    with st.expander("About"):
        st.markdown("""
**Stack**: lightkurve · TLS · batman · sklearn · XGBoost · Plotly

**Pipeline Steps**:
1. Fetch LC from MAST
2. Preprocess (SG detrend)
3. TLS / BLS detection
4. Extract 12 features
5. RF+XGB classification
6. batman transit fit
7. Visualise results
        """)


# ===========================================================================
# ── HERO HEADER
# ===========================================================================

col_logo, col_title = st.columns([1, 8])
with col_logo:
    st.markdown("# 🪐")
with col_title:
    st.markdown(
        "<h1 style='font-size:32px;font-weight:700;margin:0;color:#e6edf3'>"
        "TESS Exoplanet Transit Detection Pipeline</h1>"
        "<p style='color:#8b949e;font-size:14px;margin:4px 0 0 0'>"
        "Automated transit signal detection · classification · model fitting · ISRO prototype"
        "</p>",
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)


# ===========================================================================
# ── MODE: SINGLE STAR
# ===========================================================================

if "🔭" in mode:
    st.markdown("<div class='section-header'>🔭 Single Star Analysis</div>", unsafe_allow_html=True)

    col_input, col_btn = st.columns([3, 1])
    with col_input:
        tic_input = st.text_input(
            "TIC ID",
            value="307210830",
            help="Enter a TESS Input Catalog identifier (integer).",
            placeholder="e.g.  307210830",
        )
    with col_btn:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        run_btn = st.button("🚀  Run Pipeline", use_container_width=True)

    # Known-target quick-select
    st.markdown("**Quick select from catalog:**")
    catalog_df = None
    if CATALOG_PATH.exists():
        catalog_df = pd.read_csv(CATALOG_PATH, comment="#")
        quick_cols = st.columns(min(len(catalog_df), 5))
        for i, row in catalog_df.iterrows():
            if i >= 5:
                break
            with quick_cols[i]:
                if st.button(f"TIC {row['TIC_ID']}", key=f"quick_{i}"):
                    tic_input = str(int(row["TIC_ID"]))
                    run_btn = True

    if run_btn:
        try:
            tic_id = int(str(tic_input).strip())
        except ValueError:
            st.error("❌ Invalid TIC ID. Please enter an integer.")
            st.stop()

        st.markdown("---")
        st.markdown(f"### Processing TIC {tic_id}")

        # ── Progress UI ────────────────────────────────────────────────────
        progress_bar = st.progress(0)
        status_area = st.empty()
        log_container = st.container()

        def update_status(step: int, total: int, msg: str, state: str = "running"):
            icon = {"running": "⏳", "done": "✅", "error": "❌"}.get(state, "⏳")
            progress_bar.progress(step / total)
            status_area.markdown(
                f"<div class='step-card step-{state}'>{icon} <b>Step {step}/{total}</b>: {msg}</div>",
                unsafe_allow_html=True,
            )

        TOTAL_STEPS = 7

        try:
            # Step 1
            update_status(1, TOTAL_STEPS, "Fetching light curve from MAST …")
            lc = fetch_light_curve(tic_id)
            if lc is None:
                update_status(1, TOTAL_STEPS, "Light curve download failed.", "error")
                st.error("Could not download light curve. Check TIC ID or network connection.")
                st.stop()
            update_status(1, TOTAL_STEPS, f"Downloaded {len(lc):,} cadences.", "done")

            # Step 2
            update_status(2, TOTAL_STEPS, "Preprocessing (detrend, normalise) …")
            lc_clean = preprocess(lc)
            qm = quality_metrics(lc_clean)
            update_status(2, TOTAL_STEPS,
                          f"Preprocessed: {qm['n_cadences']:,} pts · span {qm['time_span_days']:.1f} d · "
                          f"σ={qm['flux_std']*1e6:.0f} ppm", "done")

            # Step 3
            update_status(3, TOTAL_STEPS, f"Detecting transit signal ({detection_method}) …")
            candidate = detect_signal(
                lc_clean, method=detection_method,
                period_min=period_min, period_max=period_max,
            )
            if candidate.is_valid():
                update_status(3, TOTAL_STEPS,
                              f"Signal found: P={candidate.period:.4f} d · depth={candidate.depth_ppm:.0f} ppm · "
                              f"SNR={candidate.snr:.1f}", "done")
            else:
                update_status(3, TOTAL_STEPS, "No significant periodic signal found.", "done")

            # Step 4
            update_status(4, TOTAL_STEPS, "Extracting features …")
            features = extract_features(lc_clean, candidate)
            update_status(4, TOTAL_STEPS, f"Extracted {len(features)} features.", "done")

            # Step 5
            update_status(5, TOTAL_STEPS, "Classifying signal …")
            if MODEL_PATH.exists():
                model = load_model(MODEL_PATH)
                classification, probabilities = classify_signal(features, model)
            else:
                from src.pipeline import _heuristic_classify
                classification = _heuristic_classify(candidate)
                probabilities = {classification: 1.0}
            confidence = probabilities.get(classification, 0.0) * 100
            update_status(5, TOTAL_STEPS,
                          f"Classification: {classification} ({confidence:.1f}%)", "done")

            # Step 6
            update_status(6, TOTAL_STEPS, f"Fitting batman Mandel-Agol model ({fitting_method}) …")
            fit_result = fit_transit_model(lc_clean, candidate, method=fitting_method)
            if np.isfinite(fit_result.chi2):
                update_status(6, TOTAL_STEPS,
                              f"Fit complete: Rp/Rs={fit_result.rp_rs:.4f} · χ²_r={fit_result.chi2:.3f}", "done")
            else:
                update_status(6, TOTAL_STEPS, "Fit did not converge.", "done")

            # Step 7
            update_status(7, TOTAL_STEPS, "Generating visualisation …")
            PLOTS_DIR.mkdir(parents=True, exist_ok=True)
            plot_path = PLOTS_DIR / f"TIC{tic_id}.png"
            plotly_fig = visualize_result(
                lc=lc_clean,
                candidate=candidate,
                classification=classification,
                probabilities=probabilities,
                fit_result=fit_result,
                save_path=plot_path,
                tic_id=tic_id,
            )
            update_status(7, TOTAL_STEPS, "Visualisation ready.", "done")
            progress_bar.progress(1.0)

        except Exception as exc:
            st.error(f"Pipeline error: {exc}")
            logger.exception("Pipeline error for TIC %d", tic_id)
            st.stop()

        # ── Results ────────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("<div class='section-header'>📋 Results</div>", unsafe_allow_html=True)

        # Classification header
        color = LABEL_COLORS.get(classification, "#58a6ff")
        icon = {"planet_transit": "🪐", "eclipsing_binary": "⭐", "blend": "🌫️",
                "stellar_variability": "🌊", "noise": "📡"}.get(classification, "❓")
        st.markdown(
            f"<div style='text-align:center;padding:20px;background:#161b22;"
            f"border:2px solid {color};border-radius:16px;margin:16px 0'>"
            f"<div style='font-size:48px'>{icon}</div>"
            f"<div class='class-badge' style='background:{color}22;color:{color};margin:8px 0'>"
            f"{classification.replace('_', ' ').title()}</div>"
            f"<div style='font-size:28px;font-weight:700;color:{color}'>{confidence:.1f}%</div>"
            f"<div style='color:#8b949e;font-size:12px'>Confidence</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Metric cards
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            period_str = f"{candidate.period:.4f} d" if candidate.is_valid() else "—"
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>Period</div>"
                f"<div class='metric-value'>{period_str}</div></div>",
                unsafe_allow_html=True,
            )
        with c2:
            depth_str = f"{candidate.depth_ppm:.0f} ppm" if candidate.is_valid() else "—"
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>Transit Depth</div>"
                f"<div class='metric-value'>{depth_str}</div></div>",
                unsafe_allow_html=True,
            )
        with c3:
            dur_str = f"{candidate.duration:.2f} h" if candidate.is_valid() else "—"
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>Duration</div>"
                f"<div class='metric-value'>{dur_str}</div></div>",
                unsafe_allow_html=True,
            )
        with c4:
            snr_str = f"{candidate.snr:.1f}" if candidate.is_valid() and np.isfinite(candidate.snr) else "—"
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>SNR</div>"
                f"<div class='metric-value'>{snr_str}</div></div>",
                unsafe_allow_html=True,
            )

        # Probability breakdown
        st.markdown("#### Class Probabilities")
        prob_cols = st.columns(len(probabilities))
        for i, (lbl, prob) in enumerate(sorted(probabilities.items(), key=lambda x: -x[1])):
            clr = LABEL_COLORS.get(lbl, "#58a6ff")
            with prob_cols[i]:
                st.markdown(
                    f"<div style='text-align:center;padding:10px;background:#161b22;"
                    f"border:1px solid {clr};border-radius:8px'>"
                    f"<div style='font-size:11px;color:#8b949e'>{lbl.replace('_',' ')}</div>"
                    f"<div style='font-size:20px;font-weight:700;color:{clr}'>{prob*100:.1f}%</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        # Main interactive plot
        st.markdown("#### Light Curve & Transit Model")
        st.plotly_chart(plotly_fig, use_container_width=True)

        # Tabs: Periodogram | Features | Raw Data | Export
        tab_period, tab_feat, tab_raw, tab_export = st.tabs(
            ["📈 Periodogram", "🔬 Features", "📋 Raw Data", "💾 Export"]
        )

        with tab_period:
            if candidate.power_spectrum is not None:
                pg_fig = plot_periodogram(candidate, tic_id)
                st.plotly_chart(pg_fig, use_container_width=True)
            else:
                st.info("No periodogram data available.")

        with tab_feat:
            feat_dict = features_to_dict(features)
            feat_df = pd.DataFrame([
                {"Feature": k, "Value": f"{v:.6g}"}
                for k, v in feat_dict.items()
            ])
            st.dataframe(feat_df, use_container_width=True, hide_index=True)

        with tab_raw:
            n_show = st.slider("Show N cadences", 100, min(5000, len(lc_clean)), 1000)
            raw_df = pd.DataFrame({
                "Time [BTJD]": lc_clean.time.value[:n_show],
                "Flux": lc_clean.flux.value[:n_show],
                "Flux Error": (
                    lc_clean.flux_err.value[:n_show]
                    if lc_clean.flux_err is not None
                    else [None] * n_show
                ),
            })
            st.dataframe(raw_df, use_container_width=True, hide_index=True)

        with tab_export:
            result_dict = {
                "tic_id": tic_id,
                "classification": classification,
                "confidence": confidence / 100,
                "probabilities": probabilities,
                "candidate": candidate.to_dict(),
                "fit": fit_result.to_dict(),
            }
            json_str = json.dumps(result_dict, indent=2, default=str)
            st.download_button(
                "⬇️  Download JSON Result",
                data=json_str,
                file_name=f"TIC{tic_id}_result.json",
                mime="application/json",
            )
            if plot_path.exists():
                with open(plot_path, "rb") as fp:
                    st.download_button(
                        "⬇️  Download Plot PNG",
                        data=fp.read(),
                        file_name=f"TIC{tic_id}_plot.png",
                        mime="image/png",
                    )


# ===========================================================================
# ── MODE: BATCH RUN
# ===========================================================================

elif "📊" in mode:
    st.markdown("<div class='section-header'>📊 Batch Run</div>", unsafe_allow_html=True)

    from src.pipeline import run_batch

    if CATALOG_PATH.exists():
        catalog_df = pd.read_csv(CATALOG_PATH, comment="#")
        st.markdown(f"**Catalog**: `{CATALOG_PATH.name}` — {len(catalog_df)} targets loaded")
        st.dataframe(catalog_df.head(10), use_container_width=True, hide_index=True)

        n_stars = st.slider("Number of stars to process", 1, len(catalog_df), min(3, len(catalog_df)))

        if st.button("🚀  Run Batch", use_container_width=True):
            with st.spinner("Running batch pipeline …"):
                summary = run_batch(
                    catalog_csv=CATALOG_PATH,
                    n_stars=n_stars,
                    model_path=MODEL_PATH if MODEL_PATH.exists() else None,
                    output_dir=OUTPUT_DIR,
                    detection_method=detection_method,
                    fitting_method=fitting_method,
                    period_min=period_min,
                    period_max=period_max,
                    tmag_limit=tmag_limit,
                )

            st.success(f"✅ Processed {len(summary)} stars.")
            st.dataframe(summary, use_container_width=True, hide_index=True)

            csv_bytes = summary.to_csv(index=False).encode()
            st.download_button(
                "⬇️  Download Summary CSV",
                data=csv_bytes,
                file_name="batch_summary.csv",
                mime="text/csv",
            )
    else:
        st.warning(f"Catalog not found at `{CATALOG_PATH}`. Please add `data/tic_catalog.csv`.")


# ===========================================================================
# ── MODE: TRAIN MODEL
# ===========================================================================

elif "🤖" in mode:
    st.markdown("<div class='section-header'>🤖 Train Classifier</div>", unsafe_allow_html=True)

    if LABELS_PATH.exists():
        df_labels = pd.read_csv(LABELS_PATH)
        st.markdown(f"**Training labels**: `{LABELS_PATH.name}` — {len(df_labels)} samples")
        st.dataframe(df_labels, use_container_width=True, hide_index=True)

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            n_estimators = st.slider("Number of trees", 50, 500, 300, 50)
        with col_t2:
            cv_folds = st.slider("CV folds", 2, 10, 5)

        if st.button("🤖  Train & Save Model", use_container_width=True):
            with st.spinner("Training …"):
                X, y = build_training_dataset(LABELS_PATH)
                MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                model = train_classifier(
                    X, y,
                    save_path=MODEL_PATH,
                    n_estimators=n_estimators,
                    cv_folds=cv_folds,
                )
            st.success(f"✅ Model trained and saved to `{MODEL_PATH}`.")
            st.info(f"Training samples: {X.shape[0]}  ·  Features: {X.shape[1]}")

            # Feature importance plot
            try:
                import plotly.express as px
                # Pipeline → CalibratedClassifierCV → _CalibratedClassifier → VotingClassifier
                calibrated = model.named_steps["clf"]
                cc = calibrated.calibrated_classifiers_[0]
                voter = cc.estimator
                # named_estimators_ (with underscore) holds the FITTED estimators
                rf = voter.named_estimators_["rf"]
                importances = rf.feature_importances_
                feat_imp_df = pd.DataFrame({
                    "Feature": FEATURE_NAMES,
                    "Importance": importances,
                }).sort_values("Importance", ascending=True)

                fig_imp = px.bar(
                    feat_imp_df, x="Importance", y="Feature",
                    orientation="h",
                    title="Random Forest Feature Importances",
                    color="Importance",
                    color_continuous_scale="Viridis",
                    template="plotly_dark",
                )
                st.plotly_chart(fig_imp, use_container_width=True)
            except Exception as imp_exc:
                st.info(f"Feature importance plot unavailable: {imp_exc}")
    else:
        st.warning(
            f"Labels file not found at `{LABELS_PATH}`. "
            "Please add `data/training_labels.csv` with columns: "
            "TIC_ID, label, period_days, depth_ppm, duration_hrs, snr."
        )


# ===========================================================================
# ── FOOTER
# ===========================================================================

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#444c56;font-size:12px;padding:16px'>"
    "ISRO Exoplanet Detection Pipeline · TESS / MAST · lightkurve · TLS · batman · sklearn<br>"
    "Built for rapid prototyping of transit detection and classification workflows"
    "</div>",
    unsafe_allow_html=True,
)
