#!/usr/bin/env python3
"""Build MIMIC-Pop and MIMIC-Prec from a label table and a study split.

The default split is data/mimic_split_DeepECG.csv. If its study ids do not
appear in the label table, every study is left unassigned and patients are
divided at random. If the author split is used instead, train studies are
removed and test or calibration rows must belong to the test split.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from paths import default_paths
from racoknn_config import load_config

LABEL_COLUMNS = [
    "subject_id",
    "study_id",
    "file_name",
    "age",
    "sex",
    "days_from_af",
    "days_from_latest",
]


def load_split(path: Path) -> pd.DataFrame:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".csv"))
            with zf.open(name) as handle:
                split = pd.read_csv(handle)
    else:
        split = pd.read_csv(path)
    need = {"study_id", "split"}
    missing = need - set(split.columns)
    if missing:
        raise SystemExit(f"{path} is missing columns {sorted(missing)}")
    return split[["study_id", "split"]].drop_duplicates("study_id")


def load_labels(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    rename = {
        "age_at_ecg": "age",
        "sex": "sex",
        "gender": "sex",
        "ecg_time_x": "ecg_time",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns and v not in df.columns})
    if "file_name" not in df.columns and {"subject_id", "study_id"} <= set(df.columns):
        df["file_name"] = [
            f"mimic_{int(s)}_{int(t)}.base64" for s, t in zip(df["subject_id"], df["study_id"])
        ]
    missing = [c for c in ("subject_id", "study_id", "file_name", "age", "days_from_af", "days_from_latest") if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} is missing columns {missing}")
    if "sex" not in df.columns:
        df["sex"] = "Unknown"
    if "sinus" not in df.columns:
        df["sinus"] = 1
    return df


def attach_split(labels: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    out = labels.merge(split, on="study_id", how="left")
    out["split_known"] = out["study_id"].isin(set(split["study_id"]))
    return out


def patient_roles(subject_ids: pd.Series, seed: int, cal_frac: float, test_frac: float) -> dict[int, str]:
    patients = np.array(sorted(set(subject_ids.astype("int64"))), dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n = len(patients)
    n_cal = min(n, max(1, int(round(n * cal_frac)))) if n else 0
    n_test = min(n - n_cal, max(1, int(round(n * test_frac)))) if n > n_cal else 0
    roles = {}
    for subject in patients[:n_cal]:
        roles[int(subject)] = "calibrate"
    for subject in patients[n_cal : n_cal + n_test]:
        roles[int(subject)] = "test"
    for subject in patients[n_cal + n_test :]:
        roles[int(subject)] = "adapt"
    return roles


def _positive(days_from_af: pd.Series, window_days: int) -> pd.Series:
    # Negative days_from_af means the first AF record is after the ECG.
    return days_from_af.notna() & days_from_af.ge(-window_days) & days_from_af.lt(0)


def select_pop(df: pd.DataFrame, split_applies: bool, min_age: int, window_days: int) -> pd.DataFrame:
    keep = df["sinus"].eq(1) & df["age"].ge(min_age) & (df["days_from_af"].isna() | df["days_from_af"].lt(0))
    if split_applies:
        keep = keep & df["split"].ne("train")
    out = df.loc[keep].copy()
    out["afib_5y"] = _positive(out["days_from_af"], window_days).astype("int64")
    return out


def select_prec(df: pd.DataFrame, split_applies: bool, min_age: int, window_days: int) -> pd.DataFrame:
    pos = _positive(df["days_from_af"], window_days)
    neg = df["days_from_af"].isna() & df["days_from_latest"].ge(window_days)
    keep = df["sinus"].eq(1) & df["age"].ge(min_age) & (pos | neg)
    if split_applies:
        keep = keep & df["split"].eq("test")
    out = df.loc[keep].copy()
    out["afib_5y"] = pos.loc[out.index].astype("int64")
    return out


def assign_roles(df: pd.DataFrame, seed: int, cal_frac: float, test_frac: float, test_split_only: bool) -> pd.DataFrame:
    roles = patient_roles(df["subject_id"], seed, cal_frac, test_frac)
    out = df.copy()
    out["role"] = out["subject_id"].astype("int64").map(roles)
    if test_split_only:
        blocked = out["role"].isin(["test", "calibrate"]) & out["split"].ne("test")
        out = out.loc[~blocked].copy()
    return out


def write_cohort(df: pd.DataFrame, dest: Path) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    columns = [
        "afib_5y",
        "file_name",
        "subject_id",
        "study_id",
        "age",
        "sex",
        "days_from_af",
        "days_from_latest",
    ]
    if "ecg_time" in df.columns:
        columns.append("ecg_time")
    names = {"test": "tta_test.csv", "calibrate": "tta_calibrate.csv", "adapt": "tta_train_unlabeled.csv"}
    summary = {}
    for role, name in names.items():
        part = df.loc[df["role"].eq(role)].sort_values(["subject_id", "study_id"])
        part[columns].to_csv(dest / name, index=False)
        summary[role] = {"n_ecg": int(len(part)), "n_patient": int(part["subject_id"].nunique())}
    return summary


def build(labels: pd.DataFrame, split: pd.DataFrame, pop_dir: Path, prec_dir: Path, seed: int, cal_frac: float, test_frac: float, counts_only: bool) -> None:
    split_applies = bool(labels["study_id"].isin(set(split["study_id"])).any())
    labeled = attach_split(labels, split)
    rules = load_config()["cohort"]
    min_age = int(rules["min_age_years"])
    window_days = int(rules["outcome_window_days"])
    print(f"split_applies={split_applies}")
    for cohort, selected, restrict in (
        ("mimic_pop", select_pop(labeled, split_applies, min_age, window_days), split_applies),
        ("mimic_prec", select_prec(labeled, split_applies, min_age, window_days), split_applies),
    ):
        assigned = assign_roles(selected, seed, cal_frac, test_frac, test_split_only=restrict)
        dest = pop_dir if cohort == "mimic_pop" else prec_dir
        if counts_only:
            for role in ("test", "calibrate", "adapt"):
                part = assigned.loc[assigned["role"].eq(role)]
                print(f"{cohort} {role} ecg={len(part)} patients={part['subject_id'].nunique()}")
            continue
        summary = write_cohort(assigned, dest)
        print(cohort, summary, "->", dest)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build MIMIC-Pop and MIMIC-Prec from a label table and a study split.")
    defaults = default_paths()
    parser.add_argument("--labels", type=Path, default=defaults["final_ecg_rows"])
    parser.add_argument("--split", type=Path, default=defaults["split_csv"])
    parser.add_argument("--pop-dir", type=Path, default=defaults["mimic_pop"])
    parser.add_argument("--prec-dir", type=Path, default=defaults["mimic_prec"])
    rules = load_config()["cohort"]
    parser.add_argument("--seed", type=int, default=int(rules["seed"]))
    parser.add_argument("--cal-frac", type=float, default=float(rules["calibration_fraction"]))
    parser.add_argument("--test-frac", type=float, default=float(rules["test_fraction"]))
    parser.add_argument("--counts-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build(
        load_labels(args.labels),
        load_split(args.split),
        args.pop_dir,
        args.prec_dir,
        args.seed,
        args.cal_frac,
        args.test_frac,
        args.counts_only,
    )


if __name__ == "__main__":
    main()
