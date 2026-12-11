#!/usr/bin/env python3
"""CLI entry point for model training and evaluation."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from churn.models.training import main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run churn training and evaluation with XGBoost and MLflow"
    )
    parser.add_argument("--input", type=str, required=True, help="Input CSV path")
    parser.add_argument("--target", type=str, default="Churn")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--experiment", type=str, default="Telco Churn")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
