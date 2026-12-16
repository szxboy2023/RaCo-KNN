#!/usr/bin/env python3
"""Build result/score_cache from cohort tables, specialist scores, and SSL embeddings.

Each file is named MIMIC-Pop_ResNet-50.npz or the matching Prec / EfficientNetV2
name. run_holdout_racoknn.py reads calibrate.npy from the same cohort directory
as train.npy and test.npy. This script writes that cache after those files exist.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from probability_calibration import apply_platt_and_temperature, fit_platt_and_temperature  # noqa: E402
from rs_score import compute_rationality_score  # noqa: E402
from run_holdout_racoknn import knn_mean, youden_threshold  # noqa: E402
from strategy_c_utils import apply_strategy_c, entropy_confidence  # noqa: E402

OUT = ROOT / "result" / "score_cache"
COHORTS = {
    "mimic_pop": "MIMIC-Pop",
    "mimic_prec": "MIMIC-Prec",
}
MODELS = {
    "heartwise": "ResNet-50",
    "jit": "EfficientNetV2",
}


def one(cohort_dir: Path, prefix: str) -> dict[str, np.ndarray]:
    test = pd.read_csv(cohort_dir / "tta_test.csv")
    cal = pd.read_csv(cohort_dir / "tta_calibrate.csv")
    y = test["afib_5y"].to_numpy(np.int64)
    y_cal = cal["afib_5y"].to_numpy(np.int64)
    p_test = pd.read_csv(cohort_dir / f"{prefix}_test_pred.csv")["pred"].to_numpy(np.float64)
    p_train = pd.read_csv(cohort_dir / f"{prefix}_train_pred.csv")["pred"].to_numpy(np.float64)
    p_cal = pd.read_csv(cohort_dir / f"{prefix}_calibrate_pred.csv")["pred"].to_numpy(np.float64)
    feat_train = np.load(cohort_dir / "train.npy")
    feat_test = np.load(cohort_dir / "test.npy")
    feat_cal = np.load(cohort_dir / "calibrate.npy")
    if not (len(y) == len(p_test) == len(feat_test)):
        raise SystemExit(f"{cohort_dir} {prefix} test rows are not aligned")
    if len(p_train) != len(feat_train) or len(y_cal) != len(p_cal) or len(y_cal) != len(feat_cal):
        raise SystemExit(f"{cohort_dir} {prefix} adapt or calibration rows are not aligned")
    p_raco = apply_strategy_c(p_test, compute_rationality_score(feat_train, feat_test), entropy_confidence(p_test), knn_mean(feat_train, p_train, feat_test))
    p_raco_cal = apply_strategy_c(p_cal, compute_rationality_score(feat_train, feat_cal), entropy_confidence(p_cal), knn_mean(feat_train, p_train, feat_cal))
    fit_base = fit_platt_and_temperature(y_cal, p_cal)
    fit_raco = fit_platt_and_temperature(y_cal, p_raco_cal)
    _, p_base_cal = apply_platt_and_temperature(p_cal, **fit_base)
    _, p_raco_cal_platt = apply_platt_and_temperature(p_raco_cal, **fit_raco)
    _, p_platt = apply_platt_and_temperature(p_test, **fit_base)
    _, p_raco_platt = apply_platt_and_temperature(p_raco, **fit_raco)
    return {
        "y": y,
        "age": test["age"].to_numpy(np.float64),
        "sex": test["sex"].astype(str).to_numpy(),
        "subject": test["subject_id"].to_numpy(),
        "p_raw": p_test,
        "p_raco_raw": p_raco,
        "p_platt": p_platt,
        "p_raco_platt": p_raco_platt,
        "thr_base": np.array([youden_threshold(y_cal, p_base_cal)]),
        "thr_raco": np.array([youden_threshold(y_cal, p_raco_cal_platt)]),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cohorts = ROOT / "data" / "cohorts"
    for slug, label in COHORTS.items():
        cohort_dir = cohorts / slug
        for prefix, model in MODELS.items():
            path = OUT / f"{label}_{model}.npz"
            np.savez(path, **one(cohort_dir, prefix))
            print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
