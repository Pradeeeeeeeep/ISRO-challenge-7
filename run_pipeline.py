#!/opt/miniconda3/bin/python3
"""
run_pipeline.py
===============
Command-line interface to process a single TIC ID or run a batch job.

Examples:
    # Single star
    python run_pipeline.py --tic 307210830

    # Batch run
    python run_pipeline.py --batch --catalog data/tic_catalog.csv --n 5

    # With MCMC fitting
    python run_pipeline.py --tic 307210830 --fit MCMC
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import process_star, run_batch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)


def parse_args():
    p = argparse.ArgumentParser(description="Exoplanet Transit Detection Pipeline")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tic", type=int, help="Single TIC ID to process.")
    mode.add_argument("--batch", action="store_true", help="Run batch processing.")

    p.add_argument("--catalog", default="data/tic_catalog.csv")
    p.add_argument("--n", type=int, default=5, help="Number of stars (batch mode).")
    p.add_argument("--model", default=None, help="Path to classifier joblib.")
    p.add_argument("--output", default="outputs", help="Output directory.")
    p.add_argument("--detect", default="auto", choices=["auto", "TLS", "BLS"],
                   help="Detection method.")
    p.add_argument("--fit", default="MAP", choices=["MAP", "MCMC"],
                   help="Fitting method.")
    p.add_argument("--period-min", type=float, default=0.5)
    p.add_argument("--period-max", type=float, default=50.0)
    p.add_argument("--workers", type=int, default=1, help="Parallel workers (batch).")
    return p.parse_args()


def main():
    args = parse_args()

    kwargs = dict(
        model_path=args.model,
        output_dir=args.output,
        detection_method=args.detect,
        fitting_method=args.fit,
        period_min=args.period_min,
        period_max=args.period_max,
    )

    if args.tic:
        result = process_star(args.tic, **kwargs)
        print(f"\nResult for TIC {args.tic}:")
        for k, v in result.items():
            if k not in ("traceback",):
                print(f"  {k:<22}: {v}")
    else:
        summary = run_batch(
            catalog_csv=args.catalog,
            n_stars=args.n,
            max_workers=args.workers,
            **kwargs,
        )
        print(f"\nBatch complete: {len(summary)} stars processed.")
        print(f"Summary CSV: {Path(args.output) / 'summary.csv'}")


if __name__ == "__main__":
    main()
