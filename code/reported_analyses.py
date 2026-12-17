#!/usr/bin/env python3
"""Analyses reported in the manuscript, run from a cohort directory.

Each command reads the files written by build_cohorts.py, the specialist
prediction CSVs, and the DeepECG-SSL embeddings. A newly drawn public split
will not reproduce the manuscript counts. MH-MUSE is accepted when that
cohort directory is supplied; its waveforms are not in this repository.

Commands
  ablation            Table 3 component removals
  controls            farthest-neighbor and mismatched-site repositories
  comparators         T3A, LAME, AdaNPC, and the MSP gate
  repository          repository size and, when labels exist, composition
  hyperparameters     k, alpha=beta, and covariance shrinkage
  calibration-size    Platt Brier across calibration-set sizes
  windows             drop events inside 30 or 90 days; competing death
  subgroups           age, sex, and admission race
  calibration-fit     intercept, slope, and integrated calibration index
  clinical            CHA2DS2-VASc; CHARGE-AF is code/charge_af.py
  muse-era            same-era year filter and a repository time cut
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code"))

from compute_complete_tables import eval_comparators, knn_mean_gpu  # noqa: E402
from paths import default_paths  # noqa: E402
from probability_calibration import apply_platt_and_temperature, fit_platt_and_temperature, prob_to_logit  # noqa: E402
from racoknn_config import load_config  # noqa: E402
from rs_score import compute_rationality_score  # noqa: E402
from strategy_c_utils import apply_strategy_c, entropy_confidence  # noqa: E402

PREFIX = {"heartwise": "heartwise", "resnet50": "heartwise", "jit": "jit", "efficientnetv2": "jit"}


def auc(y, p) -> float | None:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    if len(y) < 20 or np.unique(y).size < 2 or not np.isfinite(p).all():
        return None
    return float(roc_auc_score(y, p))


def load_pred(folder: Path, prefix: str, split: str) -> np.ndarray:
    path = folder / f"{prefix}_{split}_pred.csv"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    frame = pd.read_csv(path)
    if "pred" not in frame.columns:
        raise SystemExit(f"{path} has no pred column")
    return frame["pred"].to_numpy(np.float64)


def load_table(folder: Path, name: str) -> pd.DataFrame:
    path = folder / name
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    return pd.read_csv(path)


def embeddings(folder: Path, name: str) -> np.ndarray:
    path = folder / name
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    return np.load(path).astype(np.float32)


def fuse(feat_ref, p_ref, feat_query, p_query, *, farthest: bool = False, alpha=None, beta=None, shrink=None, k=None):
    cfg = load_config()
    if shrink is None:
        shrink = float(cfg["reliability"]["covariance_shrinkage"])
    p_knn = knn_mean_gpu(feat_ref, p_ref, feat_query, k=k, largest=farthest)
    rs = compute_rationality_score(feat_ref, feat_query, cov_shrink=shrink)
    return apply_strategy_c(p_query, rs, entropy_confidence(p_query), p_knn, alpha=alpha, beta=beta)


def ablation(folder: Path, prefix: str) -> dict:
    test = load_table(folder, "tta_test.csv")
    y = test["afib_5y"].to_numpy(int)
    p = load_pred(folder, prefix, "test")
    p_ref = load_pred(folder, prefix, "train")
    z_ref = embeddings(folder, "train.npy")
    z = embeddings(folder, "test.npy")
    p_knn = knn_mean_gpu(z_ref, p_ref, z)
    rs = compute_rationality_score(z_ref, z)
    conf = entropy_confidence(p)
    full = apply_strategy_c(p, rs, conf, p_knn)
    cfg = load_config()
    center = float(cfg["fusion"]["gate_center"])
    beta = float(cfg["fusion"]["beta"])
    gate = 1.0 / (1.0 + np.exp(-(beta * (conf - center))))
    repo_mean = float(np.mean(p_ref))
    shrink_only = apply_strategy_c(p, rs, conf, np.full(len(p), repo_mean))
    return {
        "n": int(len(y)),
        "baseline": auc(y, p),
        "neighborhood_only": auc(y, p_knn),
        "uniform_average": auc(y, 0.5 * p + 0.5 * p_knn),
        "reliability_entropy_without_retrieval": auc(y, shrink_only),
        "entropy_gate_without_reliability": auc(y, gate * p + (1.0 - gate) * p_knn),
        "racoknn": auc(y, full),
    }


def controls(folder: Path, prefix: str, other: Path | None) -> dict:
    test = load_table(folder, "tta_test.csv")
    y = test["afib_5y"].to_numpy(int)
    p = load_pred(folder, prefix, "test")
    z = embeddings(folder, "test.npy")
    z_ref = embeddings(folder, "train.npy")
    p_ref = load_pred(folder, prefix, "train")
    out = {
        "baseline": auc(y, p),
        "nearest": auc(y, fuse(z_ref, p_ref, z, p, farthest=False)),
        "farthest": auc(y, fuse(z_ref, p_ref, z, p, farthest=True)),
    }
    if other is not None:
        out["mismatched_site"] = auc(
            y,
            fuse(embeddings(other, "train.npy"), load_pred(other, prefix, "train"), z, p),
        )
    return out


def comparators(folder: Path, prefix: str) -> dict:
    test = load_table(folder, "tta_test.csv")
    cal = load_table(folder, "tta_calibrate.csv")
    y = test["afib_5y"].to_numpy(int)
    groups = test["subject_id"].to_numpy()
    p = load_pred(folder, prefix, "test")
    p_ref = load_pred(folder, prefix, "train")
    p_cal = load_pred(folder, prefix, "calibrate")
    z = embeddings(folder, "test.npy")
    z_ref = embeddings(folder, "train.npy")
    p_raco = fuse(z_ref, p_ref, z, p)
    return eval_comparators(z_ref, p_ref, p_cal, cal["afib_5y"].to_numpy(int), z, p, y, p_raco, groups)


def repository(folder: Path, prefix: str, sizes: list[int], draws: int, positives: int | None) -> dict:
    test = load_table(folder, "tta_test.csv")
    adapt = load_table(folder, "tta_train_unlabeled.csv")
    y = test["afib_5y"].to_numpy(int)
    p = load_pred(folder, prefix, "test")
    p_ref = load_pred(folder, prefix, "train")
    z = embeddings(folder, "test.npy")
    z_ref = embeddings(folder, "train.npy")
    rng = np.random.default_rng(0)
    rows = []
    labels = adapt["afib_5y"].to_numpy(int) if "afib_5y" in adapt.columns else None
    for size in sizes:
        if size > len(z_ref):
            continue
        values = []
        for _ in range(draws):
            if positives is not None and labels is not None:
                pos = np.flatnonzero(labels == 1)
                neg = np.flatnonzero(labels == 0)
                n_pos = min(positives, size, len(pos))
                n_neg = min(size - n_pos, len(neg))
                choice = np.concatenate([
                    rng.choice(pos, n_pos, replace=False),
                    rng.choice(neg, n_neg, replace=False),
                ])
            else:
                choice = rng.choice(len(z_ref), size, replace=False)
            values.append(auc(y, fuse(z_ref[choice], p_ref[choice], z, p, k=min(21, len(choice)))))
        rows.append({"size": size, "draws": draws, "auroc_mean": float(np.mean(values)), "auroc": values})
    return {"baseline": auc(y, p), "full_repository": auc(y, fuse(z_ref, p_ref, z, p)), "sizes": rows}


def hyperparameters(folder: Path, prefix: str) -> dict:
    test = load_table(folder, "tta_test.csv")
    y = test["afib_5y"].to_numpy(int)
    p = load_pred(folder, prefix, "test")
    p_ref = load_pred(folder, prefix, "train")
    z = embeddings(folder, "test.npy")
    z_ref = embeddings(folder, "train.npy")
    rows = []
    for k in (5, 11, 21, 51):
        rows.append({"k": k, "alpha": 2, "beta": 2, "shrink": 0.01, "auroc": auc(y, fuse(z_ref, p_ref, z, p, k=k))})
    for scale in (1.0, 2.0, 4.0):
        rows.append({"k": 21, "alpha": scale, "beta": scale, "shrink": 0.01, "auroc": auc(y, fuse(z_ref, p_ref, z, p, alpha=scale, beta=scale))})
    for shrink in (0.0, 0.01, 0.1):
        rows.append({"k": 21, "alpha": 2, "beta": 2, "shrink": shrink, "auroc": auc(y, fuse(z_ref, p_ref, z, p, shrink=shrink))})
    return {"baseline": auc(y, p), "grid": rows}


def calibration_size(folder: Path, prefix: str, sizes: list[int], repeats: int) -> dict:
    test = load_table(folder, "tta_test.csv")
    cal = load_table(folder, "tta_calibrate.csv")
    y = test["afib_5y"].to_numpy(int)
    p = load_pred(folder, prefix, "test")
    p_cal = load_pred(folder, prefix, "calibrate")
    y_cal = cal["afib_5y"].to_numpy(int)
    patients = pd.factorize(cal["subject_id"], sort=False)[0]
    groups = [np.flatnonzero(patients == i) for i in range(int(patients.max()) + 1)]
    rng = np.random.default_rng(0)
    rows = []
    for size in sizes:
        if size > len(groups):
            continue
        scores = []
        for _ in range(repeats):
            chosen = rng.choice(len(groups), size, replace=False)
            idx = np.concatenate([groups[i] for i in chosen])
            if np.unique(y_cal[idx]).size < 2:
                continue
            fit = fit_platt_and_temperature(y_cal[idx], p_cal[idx])
            _, platt = apply_platt_and_temperature(p, **fit)
            scores.append(float(brier_score_loss(y, platt)))
        rows.append({"calibration_patients": size, "repeats": len(scores), "brier_mean": float(np.mean(scores)) if scores else None})
    fit = fit_platt_and_temperature(y_cal, p_cal)
    _, platt = apply_platt_and_temperature(p, **fit)
    return {"full_calibration_brier": float(brier_score_loss(y, platt)), "sizes": rows}


def short_event_mask(days_from_af: np.ndarray, y: np.ndarray, days: int) -> np.ndarray:
    d = np.asarray(days_from_af, dtype=float)
    return (y == 1) & np.isfinite(d) & (d >= -days)


def windows(folder: Path, prefix: str, days: list[int], hosp: Path | None) -> dict:
    test = load_table(folder, "tta_test.csv")
    y = test["afib_5y"].to_numpy(int)
    p = load_pred(folder, prefix, "test")
    p_raco = fuse(embeddings(folder, "train.npy"), load_pred(folder, prefix, "train"), embeddings(folder, "test.npy"), p)
    out = {"full": {"baseline": auc(y, p), "racoknn": auc(y, p_raco), "n": int(len(y))}}
    if "days_from_af" not in test.columns:
        out["events"] = "days_from_af is not on tta_test.csv"
    else:
        out["events"] = {}
        for window in days:
            keep = ~short_event_mask(test["days_from_af"].to_numpy(), y, window)
            out["events"][f"exclude_within_{window}d"] = {
                "n": int(keep.sum()),
                "baseline": auc(y[keep], p[keep]),
                "racoknn": auc(y[keep], p_raco[keep]),
            }
    if hosp is not None and "ecg_time" in test.columns:
        subjects = set(test["subject_id"].astype(int))
        patients = pd.read_csv(hosp / "patients.csv.gz", usecols=["subject_id", "dod"])
        patients = patients.loc[patients["subject_id"].isin(subjects)].copy()
        patients["dod"] = pd.to_datetime(patients["dod"], errors="coerce")
        admissions = pd.read_csv(hosp / "admissions.csv.gz", usecols=["subject_id", "deathtime"])
        admissions = admissions.loc[admissions["subject_id"].isin(subjects)].copy()
        admissions["deathtime"] = pd.to_datetime(admissions["deathtime"], errors="coerce")
        death = pd.concat(
            [patients.set_index("subject_id")["dod"], admissions.groupby("subject_id")["deathtime"].min()],
            axis=1,
        ).min(axis=1)
        ecg_time = pd.to_datetime(test["ecg_time"])
        died = test["subject_id"].map(death)
        lag = (died - ecg_time).dt.days
        compete = (y == 0) & lag.notna().to_numpy() & (lag.to_numpy() >= 0) & (lag.to_numpy() <= 1825)
        keep = ~compete
        out["drop_competing_death_1825d"] = {
            "n_removed": int(compete.sum()),
            "n": int(keep.sum()),
            "baseline": auc(y[keep], p[keep]),
            "racoknn": auc(y[keep], p_raco[keep]),
        }
    return out


def race_groups(hosp: Path, subjects: set[int]) -> pd.Series:
    adm = pd.read_csv(hosp / "admissions.csv.gz", usecols=["subject_id", "admittime", "race"])
    adm = adm.loc[adm["subject_id"].isin(subjects)].copy()
    adm["admittime"] = pd.to_datetime(adm["admittime"])
    latest = adm.sort_values("admittime").groupby("subject_id", as_index=False).tail(1)

    def group(raw: object) -> str:
        text = str(raw).upper()
        if "WHITE" in text:
            return "White"
        if "BLACK" in text:
            return "Black"
        if "HISPANIC" in text or "LATINO" in text:
            return "Hispanic"
        if "ASIAN" in text:
            return "Asian"
        return "Other"

    latest["race_group"] = latest["race"].map(group)
    return latest.set_index("subject_id")["race_group"]


def subgroups(folder: Path, prefix: str, hosp: Path | None) -> dict:
    test = load_table(folder, "tta_test.csv")
    y = test["afib_5y"].to_numpy(int)
    p = load_pred(folder, prefix, "test")
    p_raco = fuse(embeddings(folder, "train.npy"), load_pred(folder, prefix, "train"), embeddings(folder, "test.npy"), p)
    sex = test["sex"].astype(str).str.upper().str[0] if "sex" in test.columns else test.get("gender", pd.Series(index=test.index)).astype(str).str.upper().str[0]
    age = test["age"].to_numpy(float)
    masks = {
        "female": sex.eq("F").to_numpy(),
        "male": sex.eq("M").to_numpy(),
        "age_lt_65": age < 65,
        "age_65_to_74": (age >= 65) & (age < 75),
        "age_ge_75": age >= 75,
    }
    if hosp is not None:
        groups = race_groups(hosp, set(test["subject_id"].astype(int)))
        race = test["subject_id"].map(groups).fillna("Missing")
        for name in ("White", "Black", "Hispanic", "Asian", "Other", "Missing"):
            masks[f"race_{name}"] = race.eq(name).to_numpy()
    out = {}
    for name, mask in masks.items():
        out[name] = {"n": int(mask.sum()), "baseline": auc(y[mask], p[mask]), "racoknn": auc(y[mask], p_raco[mask])}
    return out


def slope_intercept(y: np.ndarray, p: np.ndarray) -> dict:
    x = prob_to_logit(p).reshape(-1, 1)
    model = LogisticRegression(C=1e12, solver="lbfgs", max_iter=500)
    model.fit(x, y)
    pred = model.predict_proba(x)[:, 1]
    order = np.argsort(p)
    gaps = []
    for block in np.array_split(order, 10):
        if len(block) == 0:
            continue
        gaps.append(abs(float(y[block].mean()) - float(p[block].mean())))
    return {
        "intercept": float(model.intercept_[0]),
        "slope": float(model.coef_[0, 0]),
        "ici": float(np.mean(gaps)),
        "brier": float(brier_score_loss(y, p)),
        "fitted_brier": float(brier_score_loss(y, pred)),
    }


def calibration_fit(folder: Path, prefix: str) -> dict:
    test = load_table(folder, "tta_test.csv")
    cal = load_table(folder, "tta_calibrate.csv")
    y = test["afib_5y"].to_numpy(int)
    p = load_pred(folder, prefix, "test")
    p_cal = load_pred(folder, prefix, "calibrate")
    y_cal = cal["afib_5y"].to_numpy(int)
    z = embeddings(folder, "test.npy")
    z_ref = embeddings(folder, "train.npy")
    p_ref = load_pred(folder, prefix, "train")
    p_raco = fuse(z_ref, p_ref, z, p)
    z_cal = embeddings(folder, "calibrate.npy")
    p_raco_cal = fuse(z_ref, p_ref, z_cal, p_cal)
    base = fit_platt_and_temperature(y_cal, p_cal)
    raco = fit_platt_and_temperature(y_cal, p_raco_cal)
    _, p_platt = apply_platt_and_temperature(p, **base)
    _, r_platt = apply_platt_and_temperature(p_raco, **raco)
    return {"baseline": slope_intercept(y, p_platt), "racoknn": slope_intercept(y, r_platt)}


def cha2ds2(folder: Path, hosp: Path) -> dict:
    test = load_table(folder, "tta_test.csv")
    if "ecg_time" not in test.columns:
        raise SystemExit("tta_test.csv needs ecg_time for CHA2DS2-VASc")
    test = test.copy()
    test["row_id"] = np.arange(len(test))
    test["ecg_time"] = pd.to_datetime(test["ecg_time"])
    subjects = set(test["subject_id"].astype(int))
    icd = {
        "hf": ("428", "I50"),
        "htn": ("401", "402", "403", "404", "405", "I10", "I11", "I12", "I13", "I15"),
        "dm": ("250", "E10", "E11", "E12", "E13", "E14"),
        "stroke": ("434", "435", "436", "I63", "I64", "G45"),
        "mi": ("410", "412", "I21", "I22", "I252"),
        "pad": ("440", "I70", "I73", "I74"),
    }
    dx = pd.read_csv(hosp / "diagnoses_icd.csv.gz", usecols=["subject_id", "hadm_id", "icd_code"])
    dx = dx.loc[dx["subject_id"].isin(subjects)]
    adm = pd.read_csv(hosp / "admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime"])
    adm = adm.loc[adm["subject_id"].isin(subjects)].copy()
    adm["admittime"] = pd.to_datetime(adm["admittime"])
    dx = dx.merge(adm, on=["subject_id", "hadm_id"], how="inner")
    code = dx["icd_code"].astype(str).str.replace(".", "", regex=False).str.upper()
    flags = {}
    for name, prefixes in icd.items():
        hit = dx.loc[code.str.startswith(prefixes), ["subject_id", "admittime"]]
        onset = hit.groupby("subject_id", as_index=False)["admittime"].min()
        left = test[["row_id", "subject_id", "ecg_time"]].copy()
        left["_ord"] = np.int8(1)
        right = onset.rename(columns={"admittime": "ecg_time"})
        right["_ord"] = np.int8(0)
        right["seen"] = 1.0
        both = pd.concat([left, right], ignore_index=True, sort=False)
        both = both.sort_values(["subject_id", "ecg_time", "_ord"], kind="mergesort")
        both["seen"] = both.groupby("subject_id", sort=False)["seen"].ffill()
        flags[name] = both.loc[both["_ord"].eq(1)].set_index("row_id")["seen"].reindex(test["row_id"]).fillna(0).to_numpy(float)
    sex_col = "sex" if "sex" in test.columns else "gender"
    female = test[sex_col].astype(str).str.upper().str.startswith("F").to_numpy(float)
    age = test["age"].to_numpy(float)
    vascular = np.maximum(flags["mi"], flags["pad"])
    score = (
        flags["hf"] + flags["htn"] + flags["dm"] + 2.0 * flags["stroke"] + vascular
        + np.where(age >= 75, 2.0, np.where(age >= 65, 1.0, 0.0))
        + female
    )
    y = test["afib_5y"].to_numpy(int)
    return {"n": int(len(y)), "auroc": auc(y, score), "definition": "CHA2DS2-VASc points from diagnoses on admissions at or before the ECG"}


def muse_era(folder: Path, prefix: str, years: list[int]) -> dict:
    test = load_table(folder, "tta_test.csv")
    adapt = load_table(folder, "tta_train_unlabeled.csv")
    if "ecg_time" not in test.columns or "ecg_time" not in adapt.columns:
        raise SystemExit("same-era and temporal cuts need ecg_time on the test and repository tables")
    y = test["afib_5y"].to_numpy(int)
    p = load_pred(folder, prefix, "test")
    p_ref = load_pred(folder, prefix, "train")
    z = embeddings(folder, "test.npy")
    z_ref = embeddings(folder, "train.npy")
    year = pd.to_datetime(test["ecg_time"]).dt.year.to_numpy()
    keep = np.isin(year, years)
    same = {
        "years": years,
        "n": int(keep.sum()),
        "positives": int(y[keep].sum()) if keep.any() else 0,
        "negatives": int((y[keep] == 0).sum()) if keep.any() else 0,
        "baseline": auc(y[keep], p[keep]) if keep.any() else None,
        "racoknn": auc(y[keep], fuse(z_ref, p_ref, z[keep], p[keep])) if keep.any() else None,
    }
    cutoff = pd.to_datetime(test["ecg_time"]).min()
    adapt_time = pd.to_datetime(adapt["ecg_time"])
    before = (adapt_time < cutoff).to_numpy()
    temporal = {
        "repository_cutoff": str(cutoff),
        "repository_n": int(before.sum()),
        "baseline": auc(y, p),
        "racoknn": auc(y, fuse(z_ref[before], p_ref[before], z, p)) if before.any() else None,
    }
    return {"same_era": same, "repository_before_first_test_ecg": temporal}


def write(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    print("wrote", path, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one reported analysis on a cohort directory.")
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="heartwise", choices=sorted(PREFIX))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--hosp-dir", type=Path, default=default_paths()["mimic_hosp_dir"])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ablation")
    controls_p = sub.add_parser("controls")
    controls_p.add_argument("--other-cohort", type=Path, default=None)
    sub.add_parser("comparators")
    repo = sub.add_parser("repository")
    repo.add_argument("--sizes", default="100,500,1000,5000,20000")
    repo.add_argument("--draws", type=int, default=3)
    repo.add_argument("--positives", type=int, default=None)
    sub.add_parser("hyperparameters")
    cal = sub.add_parser("calibration-size")
    cal.add_argument("--sizes", default="50,100,200,500")
    cal.add_argument("--repeats", type=int, default=100)
    win = sub.add_parser("windows")
    win.add_argument("--days", default="30,90")
    sub.add_parser("subgroups")
    sub.add_parser("calibration-fit")
    sub.add_parser("clinical")
    era = sub.add_parser("muse-era")
    era.add_argument("--years", default="2017,2018,2019,2020,2021")
    args = parser.parse_args()
    prefix = PREFIX[args.prefix]
    folder = args.cohort_dir
    if args.command == "ablation":
        payload = ablation(folder, prefix)
    elif args.command == "controls":
        payload = controls(folder, prefix, args.other_cohort)
    elif args.command == "comparators":
        payload = comparators(folder, prefix)
    elif args.command == "repository":
        payload = repository(folder, prefix, [int(x) for x in args.sizes.split(",")], args.draws, args.positives)
    elif args.command == "hyperparameters":
        payload = hyperparameters(folder, prefix)
    elif args.command == "calibration-size":
        payload = calibration_size(folder, prefix, [int(x) for x in args.sizes.split(",")], args.repeats)
    elif args.command == "windows":
        hosp = args.hosp_dir if (args.hosp_dir / "patients.csv.gz").is_file() else None
        payload = windows(folder, prefix, [int(x) for x in args.days.split(",")], hosp)
    elif args.command == "subgroups":
        hosp = args.hosp_dir if (args.hosp_dir / "admissions.csv.gz").is_file() else None
        payload = subgroups(folder, prefix, hosp)
    elif args.command == "calibration-fit":
        payload = calibration_fit(folder, prefix)
    elif args.command == "clinical":
        if not (args.hosp_dir / "diagnoses_icd.csv.gz").is_file():
            raise SystemExit(f"CHA2DS2-VASc needs diagnoses in {args.hosp_dir}. CHARGE-AF is python code/charge_af.py")
        payload = cha2ds2(folder, args.hosp_dir)
    else:
        payload = muse_era(folder, prefix, [int(x) for x in args.years.split(",")])
    out = args.out or (ROOT / "result" / f"reported_{args.command}.json")
    write(payload, out)


if __name__ == "__main__":
    main()
