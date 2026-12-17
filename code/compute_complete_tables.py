#!/usr/bin/env python3
"""Compute cluster-bootstrap intervals and comparator tables for the six cohort–model pairs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for cand in (here, *here.parents):
        if (cand / "build_cohorts.py").is_file() and (cand / "paths.py").is_file():
            return cand
    raise RuntimeError("repository root not found")


ROOT = _repo_root()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code"))
from paths import default_paths  # noqa: E402

_PATHS = default_paths()

from probability_calibration import apply_platt_and_temperature, fit_platt_and_temperature  # noqa: E402
from racoknn_config import load_config  # noqa: E402
from rs_score import compute_rationality_score  # noqa: E402
from strategy_c_utils import apply_strategy_c, entropy_confidence  # noqa: E402

_CFG = load_config()
_K = int(_CFG["fusion"]["knn_k"])
_BETA = float(_CFG["fusion"]["beta"])
_CENTER = float(_CFG["fusion"]["gate_center"])
_N_BOOT = int(_CFG["uncertainty"]["n_boot"])
_SEED_PRIMARY = int(_CFG["uncertainty"]["primary_seed"])
_SEED_AUPRC = int(_CFG["uncertainty"]["auprc_seed"])
_SEED_BRIER = int(_CFG["uncertainty"]["brier_seed"])
_SEED_SUBGROUP = int(_CFG["uncertainty"]["subgroup_seed"])

CACHE_DIR = ROOT / "result" / "score_cache"
OUT_JSON = ROOT / "result" / "complete_metrics_and_tables.json"
DEVICE = torch.device("cpu")


def fast_boot_auroc_pair(
    y: np.ndarray,
    s0: np.ndarray,
    s1: np.ndarray,
    groups: np.ndarray,
    n_boot: int = _N_BOOT,
    seed: int = _SEED_PRIMARY,
) -> dict:
    """Exact tie-aware patient-cluster bootstrap for paired AUROC using pre-sorted arrays."""
    y = np.asarray(y, dtype=int)
    s0 = np.asarray(s0, dtype=np.float64)
    s1 = np.asarray(s1, dtype=np.float64)
    v0 = float(roc_auc_score(y, s0))
    v1 = float(roc_auc_score(y, s1))
    dv = v1 - v0
    if np.allclose(s0, s1) or abs(dv) < 1e-12:
        # Still compute base_ci
        pass

    def prep_sorted(s: np.ndarray):
        order = np.argsort(s, kind="mergesort")
        s_sorted = s[order]
        # Tie group boundaries
        starts = np.r_[0, np.flatnonzero(np.diff(s_sorted) != 0) + 1]
        has_ties = len(starts) < len(s)
        return order, starts, has_ties

    ord0, st0, ties0 = prep_sorted(s0)
    ord1, st1, ties1 = prep_sorted(s1)
    y0 = y[ord0]
    y1 = y[ord1]

    def w_auc(w_sorted: np.ndarray, y_sorted: np.ndarray, starts: np.ndarray, has_ties: bool) -> float:
        wp = w_sorted * y_sorted
        wn = w_sorted * (1 - y_sorted)
        tot_p = wp.sum()
        tot_n = wn.sum()
        if tot_p == 0 or tot_n == 0:
            return np.nan
        if not has_ties:
            cum_n = np.cumsum(wn)
            # strictly less negatives before each positive; no ties at same index since y in {0,1}
            u = np.sum(wp * cum_n)
        else:
            gp = np.add.reduceat(wp, starts)
            gn = np.add.reduceat(wn, starts)
            cum_n_before = np.cumsum(gn) - gn
            u = np.sum(gp * (cum_n_before + 0.5 * gn))
        return float(u / (tot_p * tot_n))

    codes, uniq = pd.factorize(groups, sort=False)
    m = len(uniq)
    rng = np.random.default_rng(seed)
    b0, b1, bd = [], [], []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, m, size=m), minlength=m)
        w = counts[codes]
        x0 = w_auc(w[ord0], y0, st0, ties0)
        if np.isnan(x0):
            continue
        x1 = w_auc(w[ord1], y1, st1, ties1)
        b0.append(x0)
        b1.append(x1)
        bd.append(x1 - x0)
    b0 = np.asarray(b0)
    b1 = np.asarray(b1)
    bd = np.asarray(bd)
    if np.allclose(s0, s1) or abs(dv) < 1e-12:
        p_two = 1.0
        diff_ci = [0.0, 0.0]
        dv = 0.0
    else:
        p_two = float(min(1.0, 2.0 * min(np.mean(bd <= 0), np.mean(bd >= 0))))
        diff_ci = [float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))]
    return {
        "base": v0,
        "base_ci": [float(np.quantile(b0, 0.025)), float(np.quantile(b0, 0.975))],
        "raco": v1,
        "raco_ci": [float(np.quantile(b1, 0.025)), float(np.quantile(b1, 0.975))],
        "diff": dv,
        "diff_ci": diff_ci,
        "p_cluster": p_two,
        "auc": v1,
    }


def knn_mean_gpu(ref: np.ndarray, ref_p: np.ndarray, query: np.ndarray, k: int | None = None, largest: bool = False, chunk: int = 2048) -> np.ndarray:
    if k is None:
        k = _K
    ref_t = torch.as_tensor(ref, dtype=torch.float32, device=DEVICE)
    ref_sq = (ref_t * ref_t).sum(1)
    pref = torch.as_tensor(ref_p, dtype=torch.float32, device=DEVICE)
    k_use = min(k, ref_t.shape[0])
    parts = []
    for start in range(0, query.shape[0], chunk):
        q = torch.as_tensor(query[start : start + chunk], dtype=torch.float32, device=DEVICE)
        dist = (q * q).sum(1, keepdim=True) + ref_sq - 2.0 * (q @ ref_t.T)
        idx = torch.topk(dist, k_use, largest=largest).indices
        parts.append(pref[idx].mean(1).detach().cpu().numpy())
    return np.concatenate(parts).astype(np.float64)


def t3a_gpu(feat_ref: np.ndarray, p_ref: np.ndarray, feat_query: np.ndarray) -> np.ndarray:
    confident = (p_ref <= 0.2) | (p_ref >= 0.8)
    if confident.sum() < 20 or np.unique((p_ref[confident] >= 0.5).astype(int)).size < 2:
        confident = np.ones(len(p_ref), dtype=bool)
    feat = feat_ref[confident]
    label = p_ref[confident] >= 0.5
    prototypes = []
    for cls in (0, 1):
        block = feat[label == cls]
        proto = block.mean(axis=0)
        proto = proto / (np.linalg.norm(proto) + 1e-8)
        prototypes.append(proto)
    query = feat_query / (np.linalg.norm(feat_query, axis=1, keepdims=True) + 1e-8)
    sims = np.stack([query @ proto for proto in prototypes], axis=1)
    sims = sims - sims.max(axis=1, keepdims=True)
    exp = np.exp(sims)
    return (exp[:, 1] / exp.sum(axis=1)).astype(np.float64)


def lame_gpu(
    feat_ref: np.ndarray,
    p_ref: np.ndarray,
    feat_query: np.ndarray,
    p_query: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """One LAME step. Neighbors and their probabilities come from the adaptation repository only."""
    if len(feat_ref) != len(p_ref):
        raise ValueError("adaptation embeddings and probabilities differ in length")
    neigh = np.clip(knn_mean_gpu(feat_ref, p_ref, feat_query, k=k, largest=False), 1e-4, 1 - 1e-4)
    prob = np.clip(p_query, 1e-4, 1 - 1e-4)
    unary = np.stack([np.log(1.0 - prob), np.log(prob)], axis=1)
    pair = np.stack([np.log(1.0 - neigh), np.log(neigh)], axis=1)
    logits = unary + pair
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return (exp[:, 1] / exp.sum(axis=1)).astype(np.float64)


def adanpc_gpu(feat_ref: np.ndarray, p_ref: np.ndarray, feat_query: np.ndarray, ks=(1, 3, 5, 11, 21, 51)) -> np.ndarray:
    votes = [knn_mean_gpu(feat_ref, p_ref, feat_query, k=k, largest=False) for k in ks]
    stack = np.stack(votes, axis=1)
    entropy = -(stack * np.log(stack.clip(1e-6, 1)) + (1 - stack) * np.log((1 - stack).clip(1e-6, 1)))
    choice = entropy.argmin(axis=1)
    return stack[np.arange(len(stack)), choice].astype(np.float64)


def cluster_boot_pair(
    y: np.ndarray,
    s0: np.ndarray,
    s1: np.ndarray,
    groups: np.ndarray,
    metric_fn,
    n_boot: int = _N_BOOT,
    seed: int = _SEED_PRIMARY,
) -> dict:
    y = np.asarray(y, dtype=int)
    s0 = np.asarray(s0, dtype=np.float64)
    s1 = np.asarray(s1, dtype=np.float64)
    v0 = float(metric_fn(y, s0))
    v1 = float(metric_fn(y, s1))
    dv = v1 - v0

    codes, uniq = pd.factorize(groups, sort=False)
    m = len(uniq)
    rng = np.random.default_rng(seed)
    b0, b1, bd = [], [], []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, m, size=m), minlength=m)
        w = counts[codes]
        pos_w = w[y == 1].sum()
        if pos_w == 0 or pos_w == w.sum():
            continue
        x0 = float(metric_fn(y, s0, sample_weight=w))
        x1 = float(metric_fn(y, s1, sample_weight=w))
        b0.append(x0)
        b1.append(x1)
        bd.append(x1 - x0)
    b0 = np.asarray(b0)
    b1 = np.asarray(b1)
    bd = np.asarray(bd)
    p_two = float(min(1.0, 2.0 * min(np.mean(bd <= 0), np.mean(bd >= 0))))
    return {
        "base": v0,
        "base_ci": [float(np.quantile(b0, 0.025)), float(np.quantile(b0, 0.975))],
        "raco": v1,
        "raco_ci": [float(np.quantile(b1, 0.025)), float(np.quantile(b1, 0.975))],
        "diff": dv,
        "diff_ci": [float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
        "p_cluster": p_two,
    }


def cluster_boot_diff_only(
    y: np.ndarray,
    s0: np.ndarray,
    s1: np.ndarray,
    groups: np.ndarray,
    n_boot: int = _N_BOOT,
    seed: int = _SEED_PRIMARY,
) -> dict:
    y = np.asarray(y, dtype=int)
    s0 = np.asarray(s0, dtype=np.float64)
    s1 = np.asarray(s1, dtype=np.float64)
    v0 = float(roc_auc_score(y, s0))
    v1 = float(roc_auc_score(y, s1))
    dv = v1 - v0
    if np.allclose(s0, s1) or abs(dv) < 1e-12:
        return {"auc": v1, "diff": 0.0, "diff_ci": [0.0, 0.0], "p_cluster": 1.0}
    codes, uniq = pd.factorize(groups, sort=False)
    m = len(uniq)
    rng = np.random.default_rng(seed)
    bd = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, m, size=m), minlength=m)
        w = counts[codes]
        pos_w = w[y == 1].sum()
        if pos_w == 0 or pos_w == w.sum():
            continue
        bd.append(float(roc_auc_score(y, s1, sample_weight=w) - roc_auc_score(y, s0, sample_weight=w)))
    bd = np.asarray(bd)
    p_two = float(min(1.0, 2.0 * min(np.mean(bd <= 0), np.mean(bd >= 0))))
    return {
        "auc": v1,
        "diff": dv,
        "diff_ci": [float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
        "p_cluster": p_two,
    }


def eval_comparators(
    z_adapt: np.ndarray,
    p_adapt: np.ndarray,
    p_cal: np.ndarray | None,
    y_cal: np.ndarray | None,
    z_test: np.ndarray,
    p_test: np.ndarray,
    y_test: np.ndarray,
    p_raco: np.ndarray,
    groups: np.ndarray,
) -> dict:
    p_knn = knn_mean_gpu(z_adapt, p_adapt, z_test, k=_K, largest=False)
    rs = compute_rationality_score(z_adapt, z_test)
    conf = entropy_confidence(p_test)
    p_knn_far = knn_mean_gpu(z_adapt, p_adapt, z_test, k=_K, largest=True)
    p_far_raco = apply_strategy_c(p_test, rs, conf, p_knn_far)

    # Entropy-only kNN gate (RS fixed at the gate center -> only confidence drives the gate)
    lam_ent = 1.0 / (1.0 + np.exp(-(_BETA * (conf - _CENTER))))
    p_ent_knn = lam_ent * p_test + (1.0 - lam_ent) * p_knn

    # MSP-confidence kNN gate. c_msp = 2*|p - 0.5| stays in [0, 1].
    c_msp = 2.0 * np.abs(p_test - 0.5)
    lam_msp = 1.0 / (1.0 + np.exp(-(_BETA * (c_msp - _CENTER))))
    p_msp_knn = lam_msp * p_test + (1.0 - lam_msp) * p_knn

    p_t3a = t3a_gpu(z_adapt, p_adapt, z_test)
    p_lame = lame_gpu(z_adapt, p_adapt, z_test, p_test, k=5)
    p_adanpc = adanpc_gpu(z_adapt, p_adapt, z_test)

    if p_cal is not None and y_cal is not None:
        cal_fit = fit_platt_and_temperature(y_cal, p_cal)
        p_temp, p_platt = apply_platt_and_temperature(p_test, **cal_fit)
    else:
        p_temp, p_platt = p_test.copy(), p_test.copy()

    methods = {
        "Baseline": p_test,
        "T3A": p_t3a,
        "LAME": p_lame,
        "AdaNPC": p_adanpc,
        "Static k-NN": p_knn,
        "Farthest-kNN control": p_far_raco,
        "Entropy -> kNN gate": p_ent_knn,
        "MSP -> kNN gate": p_msp_knn,
        "Temperature scaling": p_temp,
        "Platt scaling": p_platt,
        "RaCo-KNN": p_raco,
    }
    res = {}
    for name, sc in methods.items():
        if name == "Baseline":
            res[name] = {"auc": float(roc_auc_score(y_test, sc)), "diff": 0.0, "diff_ci": [0.0, 0.0], "p_cluster": None}
        else:
            r = fast_boot_auroc_pair(y_test, p_test, sc, groups, n_boot=_N_BOOT, seed=_SEED_PRIMARY)
            res[name] = {"auc": r["raco"], "diff": r["diff"], "diff_ci": r["diff_ci"], "p_cluster": r["p_cluster"]}
    return res


def main() -> None:
    out: dict = {"primary": {}, "subgroups": {}, "comparators": {}, "muse_repo_size": {}}
    COHORT_MAP = {"mimic_pop": "MIMIC-Pop", "mimic_prec": "MIMIC-Prec", "mh_muse": "MH-MUSE"}
    MODEL_MAP = {"resnet50": "ResNet-50", "efficientnetv2": "EfficientNetV2"}

    # 1. Primary & Subgroup cluster CIs from score_cache
    for cohort in ["mimic_pop", "mimic_prec", "mh_muse"]:
        cache_probe = CACHE_DIR / f"{COHORT_MAP[cohort]}_ResNet-50.npz"
        if not cache_probe.is_file():
            print(f"skip {cohort}: {cache_probe.name} is not in the score cache", flush=True)
            continue
        out["primary"][cohort] = {}
        out["subgroups"][cohort] = {}
        for model in ["resnet50", "efficientnetv2"]:
            d = np.load(CACHE_DIR / f"{COHORT_MAP[cohort]}_{MODEL_MAP[model]}.npz", allow_pickle=True)
            y = d["y"].astype(int)
            age = d["age"].astype(float)
            sex_raw = d["sex"]
            is_female = np.isin(np.char.upper(sex_raw.astype(str)), ["F", "FEMALE", "0"])
            is_male = np.isin(np.char.upper(sex_raw.astype(str)), ["M", "MALE", "1"])
            subj = d["subject"]
            p0 = d["p_raw"].astype(float)
            p1 = d["p_raco_raw"].astype(float)
            pl0 = d["p_platt"].astype(float)
            pl1 = d["p_raco_platt"].astype(float)

            auroc_res = fast_boot_auroc_pair(y, p0, p1, subj, n_boot=_N_BOOT, seed=_SEED_PRIMARY)
            auprc_res = cluster_boot_pair(y, p0, p1, subj, average_precision_score, n_boot=_N_BOOT, seed=_SEED_AUPRC)
            brier_res = cluster_boot_pair(y, pl0, pl1, subj, brier_score_loss, n_boot=_N_BOOT, seed=_SEED_BRIER)
            out["primary"][cohort][model] = {
                "n_ecg": int(len(y)),
                "n_patient": int(len(pd.unique(subj))),
                "pos_rate": float(y.mean()),
                "auroc": auroc_res,
                "auprc": auprc_res,
                "brier_platt": brier_res,
            }
            print(
                f"[PRIMARY] {cohort} {model}: AUROC {auroc_res['base']:.3f} [{auroc_res['base_ci'][0]:.3f},{auroc_res['base_ci'][1]:.3f}] "
                f"-> {auroc_res['raco']:.3f} [{auroc_res['raco_ci'][0]:.3f},{auroc_res['raco_ci'][1]:.3f}] "
                f"d={auroc_res['diff']:+.3f} [{auroc_res['diff_ci'][0]:+.3f},{auroc_res['diff_ci'][1]:+.3f}]",
                flush=True,
            )

            strata = [
                ("All", np.ones(len(y), dtype=bool)),
                ("Female", is_female),
                ("Male", is_male),
                ("<65", age < 65),
                ("65 to <75", (age >= 65) & (age < 75)),
                (">=75", age >= 75),
            ]
            sg_out = {}
            for sname, mask in strata:
                ym, s0m, s1m, gm = y[mask], p0[mask], p1[mask], subj[mask]
                sg_res = fast_boot_auroc_pair(ym, s0m, s1m, gm, n_boot=_N_BOOT, seed=_SEED_SUBGROUP)
                sg_res["n"] = int(mask.sum())
                sg_res["n_patient"] = int(len(pd.unique(gm)))
                sg_res["pos_rate"] = float(ym.mean())
                sg_out[sname] = sg_res
            out["subgroups"][cohort][model] = sg_out

    # 2. MH-MUSE comparators & repo size curve
    muse = _PATHS["mimic_pop"].parent / "mh_muse"
    if not (muse / "train.npy").is_file() or not (CACHE_DIR / "MH-MUSE_ResNet-50.npz").is_file():
        print("skip MH-MUSE comparators: cohort embeddings or score cache are absent", flush=True)
        muse = None
    else:
        z_mhi_adapt = np.load(muse / "train.npy").astype(np.float32)
        mhi_groups = np.load(CACHE_DIR / "MH-MUSE_ResNet-50.npz", allow_pickle=True)["subject"]
        out["comparators"]["mh_muse"] = {}
        for model, exp_dir in [
            ("resnet50", muse / "heartwise"),
            ("efficientnetv2", muse / "efficientnet"),
        ]:
            npz = np.load(exp_dir / "metrics/paper_plot_data_tta.npz", allow_pickle=True)
            z_test = npz["feat_test"].astype(np.float32)
            y_test = npz["y_test"].astype(int)
            p_test = npz["p_base_raw"].astype(np.float64)
            p_adapt = npz["p_train_cal"].astype(np.float64)
            y_cal = npz["y_cal"].astype(int)
            p_cal = npz["p_calibrate_cal_raw"].astype(np.float64)
            p_raco = np.load(CACHE_DIR / f"MH-MUSE_{MODEL_MAP[model]}.npz")["p_raco_raw"].astype(np.float64)

            out["comparators"]["mh_muse"][model] = eval_comparators(
                z_mhi_adapt, p_adapt, p_cal, y_cal, z_test, p_test, y_test, p_raco, mhi_groups
            )
            rng = np.random.default_rng(0)
            size_res = {}
            conf = entropy_confidence(p_test)
            for sz in [100, 500, 1000, len(z_mhi_adapt)]:
                if sz >= len(z_mhi_adapt):
                    size_res[str(sz)] = float(roc_auc_score(y_test, p_raco))
                else:
                    aucs = []
                    for _ in range(5):
                        idx_s = rng.choice(len(z_mhi_adapt), size=sz, replace=False)
                        rs_s = compute_rationality_score(z_mhi_adapt[idx_s], z_test)
                        knn_s = knn_mean_gpu(z_mhi_adapt[idx_s], p_adapt[idx_s], z_test, k=min(_K, sz), largest=False)
                        pr = apply_strategy_c(p_test, rs_s, conf, knn_s)
                        aucs.append(float(roc_auc_score(y_test, pr)))
                    size_res[str(sz)] = float(np.mean(aucs))
            out["muse_repo_size"][model] = size_res
            c = out["comparators"]["mh_muse"][model]
            print(
                f"[MUSE COMP] {model}: T3A={c['T3A']['auc']:.3f}, LAME={c['LAME']['auc']:.3f}, "
                f"AdaNPC={c['AdaNPC']['auc']:.3f}, Far={c['Farthest-kNN control']['auc']:.3f}, repo={size_res}",
                flush=True,
            )

    # 3. MIMIC-Pop & MIMIC-Prec comparators
    for cohort, feat_dir, hold_dir in [
        ("mimic_pop", _PATHS["mimic_pop"], _PATHS["mimic_pop"]),
        ("mimic_prec", _PATHS["mimic_prec"], _PATHS["mimic_prec"]),
    ]:
        if not (feat_dir / "train.npy").is_file() or not (CACHE_DIR / f"{COHORT_MAP[cohort]}_ResNet-50.npz").is_file():
            print(f"skip {cohort} comparators: embeddings or score cache are absent", flush=True)
            continue
        out["comparators"][cohort] = {}
        z_adapt = np.load(feat_dir / "train.npy").astype(np.float32)
        z_test = np.load(feat_dir / "test.npy").astype(np.float32)
        cal_df = pd.read_csv(hold_dir / "tta_calibrate.csv")
        test_df = pd.read_csv(hold_dir / "tta_test.csv")
        y_cal = cal_df["afib_5y"].to_numpy(int)
        y_test = test_df["afib_5y"].to_numpy(int)
        groups = test_df["subject_id"].to_numpy()
        for model, prefix in [("resnet50", "heartwise"), ("efficientnetv2", "jit")]:
            p_adapt = pd.read_csv(hold_dir / f"{prefix}_train_pred.csv")["pred"].to_numpy(np.float64)
            p_cal = pd.read_csv(hold_dir / f"{prefix}_calibrate_pred.csv")["pred"].to_numpy(np.float64)
            p_test = pd.read_csv(hold_dir / f"{prefix}_test_pred.csv")["pred"].to_numpy(np.float64)
            p_raco = np.load(CACHE_DIR / f"{COHORT_MAP[cohort]}_{MODEL_MAP[model]}.npz")["p_raco_raw"].astype(np.float64)
            out["comparators"][cohort][model] = eval_comparators(
                z_adapt, p_adapt, p_cal, y_cal, z_test, p_test, y_test, p_raco, groups
            )
            c = out["comparators"][cohort][model]
            print(
                f"[{cohort} COMP] {model}: T3A={c['T3A']['auc']:.3f}, LAME={c['LAME']['auc']:.3f}, "
                f"AdaNPC={c['AdaNPC']['auc']:.3f}, Far={c['Farthest-kNN control']['auc']:.3f}, RaCo={c['RaCo-KNN']['auc']:.3f}",
                flush=True,
            )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print("Saved:", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
