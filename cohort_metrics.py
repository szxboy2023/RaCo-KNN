#!/usr/bin/env python3
"""AUROC before and after adaptation for one cohort table.

Baseline and adapted scores are CSV files with a pred column, one row per ECG
in tta_test.csv, in the same order.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from paths import default_paths


def _pred(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    column = "pred" if "pred" in df.columns else df.columns[-1]
    return pd.to_numeric(df[column], errors="coerce")


def report(name: str, y: np.ndarray, p: pd.Series) -> None:
    ok = p.notna().to_numpy()
    if ok.sum() == 0 or y[ok].min() == y[ok].max():
        print(f"{name}: not computed")
        return
    print(
        f"{name}: n={int(ok.sum())} AUROC={roc_auc_score(y[ok], p[ok]):.3f} "
        f"AUPRC={average_precision_score(y[ok], p[ok]):.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline and adapted AUROC for a cohort.")
    parser.add_argument("--cohort-dir", type=Path, default=default_paths()["mimic_pop"])
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--adapted", type=Path, default=None)
    args = parser.parse_args()
    labels = pd.read_csv(args.cohort_dir / "tta_test.csv")
    y = labels["afib_5y"].to_numpy(int)
    baseline = args.baseline or (args.cohort_dir / "heartwise_test_pred.csv")
    adapted = args.adapted or (args.cohort_dir / "heartwise_raco_test_pred.csv")
    if not baseline.is_file():
        raise SystemExit(f"missing baseline scores: {baseline}")
    report("baseline", y, _pred(baseline))
    if adapted.is_file():
        report("adapted", y, _pred(adapted))
    else:
        print(f"adapted: no file at {adapted}")


if __name__ == "__main__":
    main()
