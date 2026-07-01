"""
src/__init__.py
Package initialiser — exposes the public API of each sub-module.

All sub-module imports are deferred via __getattr__ so that the package
loads cleanly even when optional native libraries (XGBoost/libomp,
batman-package, transitleastsquares, emcee) are absent at import time.
Individual functions raise clear ImportError messages when called without
the required dependency.
"""

__all__ = [
    "load_catalog",
    "fetch_light_curve",
    "preprocess",
    "detect_signal",
    "CandidateSignal",
    "extract_features",
    "train_classifier",
    "classify_signal",
    "load_model",
    "fit_transit_model",
    "FitResult",
    "visualize_result",
    "process_star",
    "run_batch",
]

# Lazy import map: symbol -> (module_path, attribute_name)
_LAZY = {
    "load_catalog":       ("src.ingestion",     "load_catalog"),
    "fetch_light_curve":  ("src.ingestion",     "fetch_light_curve"),
    "preprocess":         ("src.preprocessing", "preprocess"),
    "detect_signal":      ("src.detection",     "detect_signal"),
    "CandidateSignal":    ("src.detection",     "CandidateSignal"),
    "extract_features":   ("src.features",      "extract_features"),
    "train_classifier":   ("src.classifier",    "train_classifier"),
    "classify_signal":    ("src.classifier",    "classify_signal"),
    "load_model":         ("src.classifier",    "load_model"),
    "fit_transit_model":  ("src.fitting",       "fit_transit_model"),
    "FitResult":          ("src.fitting",       "FitResult"),
    "visualize_result":   ("src.visualization", "visualize_result"),
    "process_star":       ("src.pipeline",      "process_star"),
    "run_batch":          ("src.pipeline",       "run_batch"),
}


def __getattr__(name: str):
    if name in _LAZY:
        module_path, attr = _LAZY[name]
        import importlib
        mod = importlib.import_module(module_path)
        obj = getattr(mod, attr)
        # Cache in module globals so subsequent accesses are free
        globals()[name] = obj
        return obj
    raise AttributeError(f"module 'src' has no attribute {name!r}")

#for commit perpous