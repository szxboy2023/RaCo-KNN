"""Shared train/calibrate/test split helpers for TTA dataset builders."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def mimic_three_way_patient_split(
    subject_ids: Iterable[int],
    *,
    n_calibrate_patients: int = 500,
    test_frac: float = 0.5,
    seed: int = 0,
) -> tuple[set[int], set[int], set[int]]:
    """Reserve ``n_calibrate_patients`` for calibration; split remainder into test/adapt."""
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be between 0 and 1.")
    ids = np.array(sorted(pd.Series(subject_ids).dropna().astype(int).unique()))
    if len(ids) < 3:
        raise ValueError(f"Need at least 3 patients for calibrate/test/adapt split, got {len(ids)}.")

    rng = np.random.default_rng(seed)
    rng.shuffle(ids)

    n_cal = min(int(n_calibrate_patients), len(ids) - 2)
    n_cal = max(1, n_cal)
    cal_subjects = set(int(x) for x in ids[:n_cal])
    remaining = ids[n_cal:]

    n_test = max(1, int(round(len(remaining) * test_frac)))
    if n_test >= len(remaining):
        n_test = len(remaining) - 1

    test_subjects = set(int(x) for x in remaining[:n_test])
    adapt_subjects = set(int(x) for x in remaining[n_test:])
    if not adapt_subjects:
        raise ValueError("Adapt split is empty; reduce n_calibrate_patients or test_frac.")
    return cal_subjects, test_subjects, adapt_subjects


def mhi_labeled_calibrate_test_split(
    labeled_df: pd.DataFrame,
    *,
    target_ecg: int = 500,
    seed: int = 0,
    patient_col: str = "patient_name",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Patient-disjoint split: ~``target_ecg`` ECGs for calibration, remainder for test."""
    if target_ecg < 1:
        raise ValueError("target_ecg must be >= 1.")
    df = labeled_df.copy()
    df[patient_col] = df[patient_col].astype(str).str.strip()

    named = df[df[patient_col] != ""].copy()
    unnamed = df[df[patient_col] == ""].copy()
    if named.empty:
        raise ValueError("No labeled rows with patient_name for MHI calibrate/test split.")

    rng = np.random.default_rng(seed)
    patient_ids = named[patient_col].unique().tolist()
    rng.shuffle(patient_ids)

    calibrate_patients: list[str] = []
    n_ecg = 0
    for patient in patient_ids:
        if n_ecg >= target_ecg and calibrate_patients:
            break
        calibrate_patients.append(patient)
        n_ecg += int((named[patient_col] == patient).sum())

    cal_set = set(calibrate_patients)
    calibrate_df = pd.concat([named[named[patient_col].isin(cal_set)], unnamed.iloc[0:0]], ignore_index=True)
    test_df = pd.concat([named[~named[patient_col].isin(cal_set)], unnamed], ignore_index=True)
    if calibrate_df.empty or test_df.empty:
        raise RuntimeError(
            f"MHI split failed: calibrate={len(calibrate_df)} test={len(test_df)} "
            f"(target_ecg={target_ecg}, patients={len(patient_ids)})."
        )
    return calibrate_df, test_df


def assign_mimic_cohort(
    df: pd.DataFrame,
    cal_subjects: set[int],
    test_subjects: set[int],
) -> pd.DataFrame:
    """Add ``cohort`` column: calibrate | test | adapt_unlabeled."""
    out = df.copy()
    sid = out["subject_id"].astype(int)

    def _cohort(row_sid: int) -> str:
        if row_sid in cal_subjects:
            return "calibrate"
        if row_sid in test_subjects:
            return "test"
        return "adapt_unlabeled"

    out["cohort"] = sid.map(_cohort)
    unknown = out["cohort"].isna()
    if unknown.any():
        raise RuntimeError("Some rows were not assigned to calibrate/test/adapt cohorts.")
    return out
