"""
src/classifier.py
=================
ML-based transit signal classifier.

Label map
---------
0 → planet transit (confirmed / candidate)
1 → eclipsing binary (EB)
2 → blend / background EB
3 → stellar variability / starspot
4 → noise / instrumental artifact

Functions
---------
train_classifier(X_train, y_train, save_path)
    Train a VotingClassifier (RandomForest + XGBoost), tune with
    cross-validation, save with joblib.

classify_signal(features, model)
    Return predicted label string and probability dictionary.

load_model(model_path)
    Load a saved joblib classifier.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.calibration import CalibratedClassifierCV

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

from .features import FEATURE_NAMES, NUM_FEATURES

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Label definitions
# ---------------------------------------------------------------------------

LABEL_MAP: dict[int, str] = {
    0: "planet_transit",
    1: "eclipsing_binary",
    2: "blend",
    3: "stellar_variability",
    4: "noise",
}

LABEL_COLORS: dict[str, str] = {
    "planet_transit": "#00c9a7",
    "eclipsing_binary": "#ff4757",
    "blend": "#ffa502",
    "stellar_variability": "#eccc68",
    "noise": "#747d8c",
}

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    save_path: Optional[str | Path] = None,
    n_estimators: int = 300,
    cv_folds: int = 5,
) -> Pipeline:
    """
    Train a calibrated VotingClassifier on extracted transit features.

    Architecture
    ------------
    StandardScaler → VotingClassifier(RF, XGB/GBM) → CalibratedClassifierCV

    The scaler ensures XGB and RF receive well-conditioned inputs.
    Probability calibration via isotonic regression improves confidence
    scores, which are critical for the downstream display.

    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, NUM_FEATURES)
        Feature matrix (rows = stars, columns = FEATURE_NAMES).
    y_train : np.ndarray, shape (n_samples,)
        Integer labels (0–4, see LABEL_MAP).
    save_path : str or Path, optional
        Where to save the fitted pipeline with joblib.
    n_estimators : int
        Number of trees in each ensemble.
    cv_folds : int
        StratifiedKFold folds for cross-validation reporting.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Fitted, calibrated classifier pipeline.
    """
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=int)

    if X.shape[1] != NUM_FEATURES:
        raise ValueError(
            f"Expected {NUM_FEATURES} features, got {X.shape[1]}. "
            f"Feature names: {FEATURE_NAMES}"
        )

    # Build base classifiers
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    if _HAS_XGB:
        xgb = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=42,
            verbosity=0,
            nthread=4,          # use 4 CPU threads for XGBoost
            enable_categorical=True,
        )
        base_voters = [("rf", rf), ("xgb", xgb)]

    else:
        logger.info("xgboost not available; using GradientBoosting as second voter.")
        gbm = GradientBoostingClassifier(
            n_estimators=n_estimators,
            max_depth=5,
            learning_rate=0.05,
            random_state=42,
        )
        base_voters = [("rf", rf), ("gbm", gbm)]

    voter = VotingClassifier(estimators=base_voters, voting="soft", n_jobs=-1)

    # Calibrate probabilities with isotonic regression.
    # Use cv=2 so it works even with very small training datasets.
    calibrated = CalibratedClassifierCV(voter, cv=2, method="isotonic")

    # Full pipeline: scale → vote → calibrate
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", calibrated),
    ])

    pipeline.fit(X, y)

    # Cross-validation report — auto-scale folds to available minority samples
    min_class_count = int(np.bincount(y).min())
    safe_folds = max(2, min(cv_folds, min_class_count))
    if safe_folds < cv_folds:
        logger.warning(
            "Reducing CV folds from %d to %d (min class has only %d samples).",
            cv_folds, safe_folds, min_class_count,
        )
    cv = StratifiedKFold(n_splits=safe_folds, shuffle=True, random_state=42)
    try:
        cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1_weighted")
        logger.info(
            "CV F1 (weighted): %.3f ± %.3f over %d folds.",
            cv_scores.mean(), cv_scores.std(), safe_folds,
        )
    except Exception as cv_exc:
        logger.warning("Cross-validation skipped: %s", cv_exc)

    # Training-set metrics (for sanity check)
    y_pred = pipeline.predict(X)
    present_labels = sorted(np.unique(y).tolist())
    present_names  = [LABEL_MAP.get(l, str(l)) for l in present_labels]
    logger.info(
        "Training classification report:\n%s",
        classification_report(y, y_pred,
                              labels=present_labels,
                              target_names=present_names),
    )

    # Feature importances (only available from RF inside the VotingClassifier)
    _log_feature_importances(pipeline)

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, save_path)
        logger.info("Model saved to %s", save_path)

    return pipeline


def _log_feature_importances(pipeline: Pipeline) -> None:
    """Try to extract and log RF feature importances from a fitted pipeline."""
    try:
        calibrated = pipeline.named_steps["clf"]
        # Dig into CalibratedClassifierCV → VotingClassifier → RF
        base = calibrated.calibrated_classifiers_[0].estimator
        rf = dict(base.estimators)["rf"]
        importances = rf.feature_importances_
        pairs = sorted(zip(FEATURE_NAMES, importances), key=lambda x: -x[1])
        lines = "\n".join(f"  {n:<30} {v:.4f}" for n, v in pairs)
        logger.info("RF Feature importances:\n%s", lines)
    except Exception:
        pass  # Non-critical


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def classify_signal(
    features: np.ndarray,
    model: Pipeline,
) -> tuple[str, dict[str, float]]:
    """
    Classify a transit signal given its feature vector.

    Parameters
    ----------
    features : np.ndarray, shape (NUM_FEATURES,)
        Output of ``extract_features()``.
    model : sklearn Pipeline
        Fitted classifier pipeline from ``train_classifier()`` or
        ``load_model()``.

    Returns
    -------
    label : str
        Predicted class name (from LABEL_MAP).
    probabilities : dict[str, float]
        Probability for each class, keyed by class name.
    """
    x = np.asarray(features, dtype=np.float64).reshape(1, -1)

    label_idx = int(model.predict(x)[0])
    proba = model.predict_proba(x)[0]

    # Build full probability dict
    classes = list(model.classes_) if hasattr(model, "classes_") else list(range(len(proba)))
    prob_dict = {
        LABEL_MAP.get(int(c), str(c)): round(float(p), 4)
        for c, p in zip(classes, proba)
    }

    label = LABEL_MAP.get(label_idx, "unknown")
    confidence = prob_dict.get(label, 0.0)

    logger.info(
        "Classification → %s (confidence=%.1f%%)",
        label, confidence * 100,
    )
    return label, prob_dict


# ---------------------------------------------------------------------------
# Model persistence
# ---------------------------------------------------------------------------

def load_model(model_path: str | Path) -> Pipeline:
    """
    Load a saved classifier pipeline from disk.

    Parameters
    ----------
    model_path : str or Path
        Path to a joblib file previously saved by ``train_classifier()``.

    Returns
    -------
    sklearn Pipeline
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = joblib.load(model_path)
    logger.info("Loaded classifier from %s", model_path)
    return model


def build_training_dataset(
    labels_csv: str | Path,
    lc_feature_cache: Optional[dict] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build (X, y) arrays from a labels CSV.

    The CSV must have columns: TIC_ID, label, period_days, depth_ppm,
    duration_hrs, snr.  Additional precomputed feature columns are used
    if present, otherwise a simplified feature vector is constructed from
    the available metadata.

    Parameters
    ----------
    labels_csv : str or Path
        Path to the training labels CSV.
    lc_feature_cache : dict, optional
        Mapping {tic_id: feature_vector} from previously run
        ``extract_features()`` calls.  If provided, these are used
        instead of the simpler CSV-derived features.

    Returns
    -------
    (X, y) tuple of numpy arrays.
    """
    df = pd.read_csv(labels_csv)
    required = {"TIC_ID", "label", "period_days", "depth_ppm", "duration_hrs", "snr"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"labels_csv missing columns: {missing}")

    X_rows = []
    y_rows = []

    for _, row in df.iterrows():
        tic_id = int(row["TIC_ID"])
        label = int(row["label"])

        if lc_feature_cache and tic_id in lc_feature_cache:
            feat = lc_feature_cache[tic_id]
        else:
            # Construct a minimal feature vector from CSV columns
            period = float(row["period_days"])
            depth_ppm = float(row["depth_ppm"])
            duration_hrs = float(row["duration_hrs"])
            snr = float(row.get("snr", 0.0))
            depth_frac = depth_ppm / 1e6
            rp_rs = np.sqrt(depth_frac) if depth_frac > 0 else 0.0
            feat = np.array([
                period,              # period_days
                duration_hrs,        # duration_hrs
                depth_ppm,           # depth_ppm
                snr,                 # snr
                0.0,                 # sde (unknown)
                0.0,                 # odd_even_ratio (unknown)
                0.0,                 # secondary_depth_ppm (unknown)
                1.0,                 # shape_ratio (assume flat)
                0.5,                 # ingress_egress_ratio (neutral)
                (duration_hrs / 24.0) / period if period > 0 else 0.0,  # duty_cycle
                depth_ppm / (snr * 1e6) if snr > 0 else 0.0,            # flux_std proxy
                rp_rs,               # rp_rs
            ], dtype=np.float64)

        X_rows.append(feat)
        y_rows.append(label)

    X = np.stack(X_rows, axis=0)
    y = np.array(y_rows, dtype=int)
    logger.info("Built training dataset: %d samples, %d features.", X.shape[0], X.shape[1])
    return X, y
