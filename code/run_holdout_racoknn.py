"""RaCo-KNN on the pretraining-held-out MIMIC cohorts.

Uses freshly extracted SSL embeddings and the submitted raw specialist
probabilities. Platt scaling is fit on the held-out calibration ECGs.
Youden thresholds are chosen on those Platt scores and applied unchanged
to the test set. Uncertainty is a patient-level cluster bootstrap.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for cand in (here, *here.parents):
        if (cand / "build_cohorts.py").is_file() and (cand / "paths.py").is_file():
            return cand
    raise RuntimeError("repository root not found")


ROOT = _repo_root()
sys.path.insert(0, str(ROOT / "code"))

from probability_calibration import apply_platt_and_temperature, fit_platt_and_temperature
from racoknn_config import load_config
from strategy_c_utils import apply_strategy_c, entropy_confidence

HOLDOUT = Path(os.environ.get("RACOKNN_HOLDOUT", ROOT / "data" / "cohorts"))
FEAT = Path(os.environ.get("RACOKNN_FEAT", ROOT / "data" / "cohorts"))
OUT = Path(os.environ.get("RACOKNN_OUT", ROOT / "result"))
_CFG = load_config()
K = int(_CFG["fusion"]["knn_k"])
N_BOOT = int(_CFG["uncertainty"]["n_boot"])
SEED = int(_CFG["uncertainty"]["primary_seed"])


def knn_mean(ref: np.ndarray, ref_p: np.ndarray, query: np.ndarray, k: int = K, chunk: int = 2048) -> np.ndarray:
    import torch

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ref_t = torch.as_tensor(ref, device=device)
    ref_sq = (ref_t * ref_t).sum(1)
    pref = torch.as_tensor(ref_p, dtype=torch.float32, device=device)
    k_use = min(k, ref_t.shape[0])
    parts = []
    for start in range(0, query.shape[0], chunk):
        q = torch.as_tensor(query[start : start + chunk], device=device)
        dist = (q * q).sum(1, keepdim=True) + ref_sq - 2.0 * (q @ ref_t.T)
        idx = torch.topk(dist, k_use, largest=False).indices
        parts.append(pref[idx].mean(1).detach().cpu().numpy())
    return np.concatenate(parts)


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    # roc_curve puts an infinite threshold in the first position.
    finite = np.isfinite(thr)
    j = tpr[finite] - fpr[finite]
    return float(thr[finite][int(np.argmax(j))])


def binary_counts(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = p >= thr
    y = y.astype(bool)
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    tn = int(np.sum(~pred & ~y))
    fn = int(np.sum(~pred & y))
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    npv = tn / (tn + fn) if tn + fn else float("nan")
    f1 = 2 * ppv * sens / (ppv + sens) if ppv + sens else float("nan")
    return {
        "threshold": thr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": sens,
        "specificity": spec,
        "ppv": ppv,
        "npv": npv,
        "f1": f1,
    }


def cluster_indices(subjects: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(subjects, kind="mergesort")
    sorted_ids = subjects[order]
    cuts = np.flatnonzero(np.diff(sorted_ids)) + 1
    return np.split(order, cuts)


def cluster_bootstrap(y, p_base, p_raco, groups: list[np.ndarray], n_boot: int = N_BOOT) -> dict:
    rng = np.random.default_rng(SEED)
    n_g = len(groups)
    deltas = np.empty(n_boot)
    base = np.empty(n_boot)
    raco = np.empty(n_boot)
    for i in range(n_boot):
        draw = rng.integers(0, n_g, n_g)
        idx = np.concatenate([groups[j] for j in draw])
        yy = y[idx]
        if yy.min() == yy.max():
            base[i] = raco[i] = deltas[i] = np.nan
            continue
        base[i] = roc_auc_score(yy, p_base[idx])
        raco[i] = roc_auc_score(yy, p_raco[idx])
        deltas[i] = raco[i] - base[i]
    def ci(a):
        lo, hi = np.nanpercentile(a, [2.5, 97.5])
        return float(lo), float(hi)
    # Two-sided cluster p: fraction of bootstrap deltas on the other side of 0, times 2.
    d = deltas[np.isfinite(deltas)]
    p = 2.0 * min(np.mean(d <= 0), np.mean(d >= 0))
    return {
        "n_boot": int(np.isfinite(deltas).sum()),
        "baseline_auc_ci": ci(base),
        "racoknn_auc_ci": ci(raco),
        "delta_auc_ci": ci(deltas),
        "cluster_p": float(min(p, 1.0)),
    }


def one_ecg_per_patient(df: pd.DataFrame) -> np.ndarray:
    time = pd.to_datetime(df["ecg_time"])
    order = np.lexsort((time.to_numpy(), df["subject_id"].to_numpy()))
    subjects = df["subject_id"].to_numpy()[order]
    keep = np.empty(len(df), dtype=bool)
    keep[order] = np.concatenate([[True], subjects[1:] != subjects[:-1]])
    return np.flatnonzero(keep)


def run_model(cohort: str, model: str) -> dict:
    from rs_score import compute_rationality_score

    folder = HOLDOUT / cohort
    test = pd.read_csv(folder / "tta_test.csv")
    cal = pd.read_csv(folder / "tta_calibrate.csv")
    prefix = "heartwise" if model == "ResNet-50" else "jit"
    p_test = pd.read_csv(folder / f"{prefix}_test_pred.csv")["pred"].to_numpy(np.float64)
    p_train = pd.read_csv(folder / f"{prefix}_train_pred.csv")["pred"].to_numpy(np.float64)
    p_cal = pd.read_csv(folder / f"{prefix}_calibrate_pred.csv")["pred"].to_numpy(np.float64)
    feat_train = np.load(FEAT / cohort / "train.npy")
    feat_test = np.load(FEAT / cohort / "test.npy")
    feat_cal = np.load(FEAT / cohort / "calibrate.npy")
    y = test["afib_5y"].to_numpy(np.int64)
    y_cal = cal["afib_5y"].to_numpy(np.int64)
    if not (len(y) == len(p_test) == len(feat_test)):
        raise SystemExit(f"{cohort} {model} test alignment failed")
    if not (len(p_train) == len(feat_train)):
        raise SystemExit(f"{cohort} {model} adapt alignment failed")
    if not (len(y_cal) == len(p_cal) == len(feat_cal)):
        raise SystemExit(f"{cohort} {model} calibrate alignment failed")
    print(f"start {cohort} {model} test={len(y)} adapt={len(p_train)}", flush=True)

    p_knn = knn_mean(feat_train, p_train, feat_test)
    rs = compute_rationality_score(feat_train, feat_test)
    p_raco = apply_strategy_c(p_test, rs, entropy_confidence(p_test), p_knn)
    print(f"  fused {cohort} {model}", flush=True)
    p_knn_cal = knn_mean(feat_train, p_train, feat_cal)
    rs_cal = compute_rationality_score(feat_train, feat_cal)
    p_raco_cal = apply_strategy_c(p_cal, rs_cal, entropy_confidence(p_cal), p_knn_cal)

    platt_base = fit_platt_and_temperature(y_cal, p_cal)
    platt_raco = fit_platt_and_temperature(y_cal, p_raco_cal)
    _, p_base_cal_platt = apply_platt_and_temperature(p_cal, **platt_base)
    _, p_raco_cal_platt = apply_platt_and_temperature(p_raco_cal, **platt_raco)
    _, p_base_platt = apply_platt_and_temperature(p_test, **platt_base)
    _, p_raco_platt = apply_platt_and_temperature(p_raco, **platt_raco)

    thr_base = youden_threshold(y_cal, p_base_cal_platt)
    thr_raco = youden_threshold(y_cal, p_raco_cal_platt)
    groups = cluster_indices(test["subject_id"].to_numpy())
    boot = cluster_bootstrap(y, p_test, p_raco, groups)
    earliest = one_ecg_per_patient(test)
    row = {
        "cohort": cohort,
        "model": model,
        "n_ecg": int(len(y)),
        "n_patient": int(test["subject_id"].nunique()),
        "prevalence": float(y.mean()),
        "adapt_n": int(len(p_train)),
        "calibrate_n": int(len(y_cal)),
        "baseline_auroc": float(roc_auc_score(y, p_test)),
        "racoknn_auroc": float(roc_auc_score(y, p_raco)),
        "delta_auroc": float(roc_auc_score(y, p_raco) - roc_auc_score(y, p_test)),
        "baseline_auprc": float(average_precision_score(y, p_test)),
        "racoknn_auprc": float(average_precision_score(y, p_raco)),
        "baseline_brier_raw": float(brier_score_loss(y, p_test)),
        "racoknn_brier_raw": float(brier_score_loss(y, p_raco)),
        "baseline_brier_platt": float(brier_score_loss(y, p_base_platt)),
        "racoknn_brier_platt": float(brier_score_loss(y, p_raco_platt)),
        "baseline_youden": binary_counts(y, p_base_platt, thr_base),
        "racoknn_youden": binary_counts(y, p_raco_platt, thr_raco),
        "cluster_bootstrap": boot,
        "one_ecg_per_patient_n": int(len(earliest)),
        "one_ecg_baseline_auroc": float(roc_auc_score(y[earliest], p_test[earliest])),
        "one_ecg_racoknn_auroc": float(roc_auc_score(y[earliest], p_raco[earliest])),
    }
    print(json.dumps({k: row[k] for k in ("cohort", "model", "n_ecg", "baseline_auroc", "racoknn_auroc", "delta_auroc")}))
    return row


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    cohorts = os.environ.get("RACOKNN_COHORTS", "mimic_pop,mimic_prec").split(",")
    for cohort in cohorts:
        for model in ("ResNet-50", "EfficientNetV2"):
            rows.append(run_model(cohort, model))
    (OUT / "holdout_primary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    flat = []
    for row in rows:
        flat.append(
            {
                "cohort": row["cohort"],
                "model": row["model"],
                "n_ecg": row["n_ecg"],
                "n_patient": row["n_patient"],
                "prevalence": round(row["prevalence"], 4),
                "baseline_auroc": round(row["baseline_auroc"], 4),
                "racoknn_auroc": round(row["racoknn_auroc"], 4),
                "delta_auroc": round(row["delta_auroc"], 4),
                "delta_ci_low": round(row["cluster_bootstrap"]["delta_auc_ci"][0], 4),
                "delta_ci_high": round(row["cluster_bootstrap"]["delta_auc_ci"][1], 4),
                "cluster_p": row["cluster_bootstrap"]["cluster_p"],
                "baseline_auprc": round(row["baseline_auprc"], 4),
                "racoknn_auprc": round(row["racoknn_auprc"], 4),
                "baseline_brier_platt": round(row["baseline_brier_platt"], 4),
                "racoknn_brier_platt": round(row["racoknn_brier_platt"], 4),
                "one_ecg_baseline_auroc": round(row["one_ecg_baseline_auroc"], 4),
                "one_ecg_racoknn_auroc": round(row["one_ecg_racoknn_auroc"], 4),
            }
        )
    pd.DataFrame(flat).to_csv(OUT / "holdout_primary.csv", index=False)
    print(pd.DataFrame(flat).to_string(index=False))


if __name__ == "__main__":
    main()
