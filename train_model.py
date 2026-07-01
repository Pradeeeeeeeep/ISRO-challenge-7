#!/opt/miniconda3/bin/python3
"""
train_model.py
==============
Standalone script to train the transit signal classifier on the
curated labeled dataset and save the model to models/classifier.joblib.

Usage:
    python train_model.py
    python train_model.py --labels data/training_labels.csv --trees 500
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).parent))

from src.classifier import build_training_dataset, train_classifier, LABEL_MAP  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Train the exoplanet transit classifier.")
    p.add_argument("--labels", default="data/training_labels.csv",
                   help="Path to training labels CSV.")
    p.add_argument("--model-out", default="models/classifier.joblib",
                   help="Where to save the trained model.")
    p.add_argument("--trees", type=int, default=300,
                   help="Number of estimators (trees) in each ensemble.")
    p.add_argument("--cv", type=int, default=5,
                   help="Cross-validation folds.")
    return p.parse_args()


def main():
    args = parse_args()
    labels_path = Path(args.labels)
    model_path = Path(args.model_out)

    if not labels_path.exists():
        logger.error("Labels file not found: %s", labels_path)
        sys.exit(1)

    logger.info("Building training dataset from %s ...", labels_path)
    X, y = build_training_dataset(labels_path)
    logger.info("Dataset: %d samples × %d features.", X.shape[0], X.shape[1])
    logger.info("Label distribution: %s",
                {LABEL_MAP.get(int(k), str(k)): int(v)
                 for k, v in zip(*[*map(list, __import__("numpy").unique(y, return_counts=True))])})

    model_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Training classifier (%d trees, %d-fold CV) ...", args.trees, args.cv)
    pipeline = train_classifier(
        X, y,
        save_path=model_path,
        n_estimators=args.trees,
        cv_folds=args.cv,
    )

    logger.info("✅ Model saved to %s", model_path)


if __name__ == "__main__":
    main()
