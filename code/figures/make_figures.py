"""Figures 2–5 and the calibration-component figure from the score cache.

MIMIC-Pop is the acquisition-time cohort. Youden thresholds are fit on
calibration-set Platt scores and applied unchanged to the test set.
Subgroup intervals are patient-cluster bootstrap intervals.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for cand in (here, *here.parents):
        if (cand / "build_cohorts.py").is_file() and (cand / "paths.py").is_file():
            return cand
    raise RuntimeError("repository root not found")


ROOT = _repo_root()
sys.path.insert(0, str(ROOT / "code"))

from confusion_migration_plot import draw_confusion_migration_on_ax, migration_legend_handles_labels
from probability_calibration import apply_platt_and_temperature, fit_platt_and_temperature
from racoknn_config import load_config
from rs_score import compute_rationality_score
from run_holdout_racoknn import cluster_indices, knn_mean, youden_threshold
from strategy_c_utils import apply_strategy_c, entropy_confidence

OUT = ROOT / "result"
CACHE = ROOT / "result" / "score_cache"
_CFG = load_config()
N_BOOT = int(_CFG["uncertainty"]["n_boot"])
SEED = int(_CFG["uncertainty"]["primary_seed"])
BLUE = "#1F4E79"
CORAL = "#C65D4E"
BLUE_SOFT = "#6C9AC3"
CORAL_SOFT = "#DF9386"
SLATE = "#334155"


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "font.size": 11.5,
            "axes.labelsize": 12.5,
            "axes.titlesize": 13,
            "legend.fontsize": 10,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "axes.linewidth": 0.85,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def thin(x, y, n=400):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) <= n:
        return x, y
    idx = np.linspace(0, len(x) - 1, n).astype(int)
    return x[idx], y[idx]


def fuse_query(feat_train, p_train, feat_query, p_query):
    p_knn = knn_mean(feat_train, p_train, feat_query)
    rs = compute_rationality_score(feat_train, feat_query)
    return apply_strategy_c(p_query, rs, entropy_confidence(p_query), p_knn)


def load_pack(cohort: str, model: str) -> dict:
    z = np.load(CACHE / f"{cohort}_{model}.npz", allow_pickle=True)
    return {
        "cohort": cohort,
        "model": model,
        "y": z["y"],
        "age": z["age"],
        "sex": z["sex"],
        "subject": z["subject"],
        "p_raw": z["p_raw"],
        "p_raco_raw": z["p_raco_raw"],
        "p_platt": z["p_platt"],
        "p_raco_platt": z["p_raco_platt"],
        "thr_base": float(z["thr_base"][0]),
        "thr_raco": float(z["thr_raco"][0]),
    }


def cluster_ci(y, p, subjects, n_boot=N_BOOT, seed=SEED):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=np.float64)
    codes, uniq = pd.factorize(np.asarray(subjects), sort=False)
    m = len(uniq)
    rng = np.random.default_rng(seed)
    point = float(roc_auc_score(y, p))

    order = np.argsort(p, kind="mergesort")
    p_s = p[order]
    y_s = y[order]
    starts = np.r_[0, np.flatnonzero(np.diff(p_s) != 0) + 1]
    has_ties = len(starts) < len(p)

    vals = np.empty(n_boot)
    for i in range(n_boot):
        counts = np.bincount(rng.integers(0, m, m), minlength=m)
        w = counts[codes][order]
        wp = w * y_s
        wn = w * (1 - y_s)
        tp, tn = wp.sum(), wn.sum()
        if tp == 0 or tn == 0:
            vals[i] = np.nan
            continue
        if not has_ties:
            u = np.sum(wp * np.cumsum(wn))
        else:
            gp = np.add.reduceat(wp, starts)
            gn = np.add.reduceat(wn, starts)
            u = np.sum(gp * (np.cumsum(gn) - gn + 0.5 * gn))
        vals[i] = u / (tp * tn)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def masks(pack):
    age = pack["age"]
    sex = pack["sex"]
    return [
        ("Overall", np.ones(len(age), dtype=bool)),
        ("Male", sex == "M"),
        ("Female", sex == "F"),
        ("Age <65", age < 65),
        ("Age 65 to <75", (age >= 65) & (age < 75)),
        ("Age ≥75", age >= 75),
    ]


def deciles(y, p):
    order = np.argsort(p)
    edges = np.linspace(0, len(p), 11).astype(int)
    xs, ys = [], []
    for i in range(10):
        idx = order[edges[i] : edges[i + 1]]
        if len(idx) == 0:
            continue
        xs.append(float(p[idx].mean()))
        ys.append(float(y[idx].mean()))
    return np.array(xs), np.array(ys)


def net_benefit(y, p, thresholds):
    y = np.asarray(y).astype(bool)
    n = len(y)
    out = np.empty(len(thresholds))
    for i, pt in enumerate(thresholds):
        pred = p >= pt
        tp = np.count_nonzero(pred & y)
        fp = np.count_nonzero(pred & ~y)
        out[i] = tp / n - fp / n * (pt / (1.0 - pt))
    return out


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name, flush=True)


def _panel_tag(ax, letter: str) -> None:
    ax.text(-0.12, 1.08, letter, transform=ax.transAxes, fontsize=13.5, fontweight="bold", va="top", ha="left", color="#0F172A")


def figure2(packs) -> None:
    cohorts = ["MIMIC-Pop", "MIMIC-Prec", "MH-MUSE"]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.2))
    letters = [["A", "B", "C"], ["D", "E", "F"]]
    for col, cohort in enumerate(cohorts):
        res = packs[(cohort, "ResNet-50")]
        eff = packs[(cohort, "EfficientNetV2")]
        ax_roc, ax_prc = axes[0, col], axes[1, col]
        _panel_tag(ax_roc, letters[0][col])
        _panel_tag(ax_prc, letters[1][col])
        for pack, color, name in (
            (res, BLUE, "ResNet-50"),
            (eff, CORAL, "EfficientNetV2"),
        ):
            y = pack["y"]
            fpr, tpr, _ = roc_curve(y, pack["p_raw"])
            fpr, tpr = thin(fpr, tpr)
            fpr2, tpr2, _ = roc_curve(y, pack["p_raco_raw"])
            fpr2, tpr2 = thin(fpr2, tpr2)
            a0 = roc_auc_score(y, pack["p_raw"])
            a1 = roc_auc_score(y, pack["p_raco_raw"])
            ax_roc.plot(fpr, tpr, color=color, lw=2.1, label=f"{name} Base ({a0:.3f})")
            ax_roc.plot(fpr2, tpr2, color=color, lw=2.1, ls="--", label=f"{name} RaCo ({a1:.3f})")
            prec, rec, _ = precision_recall_curve(y, pack["p_raw"])
            rec, prec = thin(rec, prec)
            prec2, rec2, _ = precision_recall_curve(y, pack["p_raco_raw"])
            rec2, prec2 = thin(rec2, prec2)
            p0 = average_precision_score(y, pack["p_raw"])
            p1 = average_precision_score(y, pack["p_raco_raw"])
            ax_prc.plot(rec, prec, color=color, lw=2.1, label=f"{name} Base ({p0:.3f})")
            ax_prc.plot(rec2, prec2, color=color, lw=2.1, ls="--", label=f"{name} RaCo ({p1:.3f})")
        ax_roc.plot([0, 1], [0, 1], color="#888888", lw=0.9, ls=":")
        prev = packs[(cohort, "ResNet-50")]["y"].mean()
        ax_prc.axhline(prev, color="#888888", lw=0.9, ls=":", label=f"Prevalence ({prev:.3f})")
        ax_roc.set_title(f"{cohort} — ROC", fontweight="bold")
        ax_prc.set_title(f"{cohort} — Precision–Recall", fontweight="bold")
        ax_roc.set_xlim(0, 1)
        ax_roc.set_ylim(0, 1)
        ax_prc.set_xlim(0, 1)
        ax_prc.set_ylim(0, 1)
        ax_roc.set_xlabel("1 − Specificity")
        ax_prc.set_xlabel("Recall (Sensitivity)")
        if col == 0:
            ax_roc.set_ylabel("Sensitivity")
            ax_prc.set_ylabel("Precision")
        ax_roc.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=9.6, loc="lower right")
        ax_prc.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=9.4, loc="lower left" if cohort == "MH-MUSE" else "upper right")
    fig.tight_layout()
    save(fig, "Figure_2_ROC_PRC")


def figure3(packs) -> None:
    cohorts = ["MIMIC-Pop", "MIMIC-Prec", "MH-MUSE"]
    models = ["ResNet-50", "EfficientNetV2"]
    letters = [["A", "B", "C"], ["D", "E", "F"]]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.4))
    for row, model in enumerate(models):
        for col, cohort in enumerate(cohorts):
            pack = packs[(cohort, model)]
            ax = axes[row, col]
            draw_confusion_migration_on_ax(
                ax,
                pack["y"],
                pack["p_platt"],
                pack["p_raco_platt"],
                pack["thr_base"],
                pack["thr_raco"],
                title=f"{cohort}, {model}",
                show_ylabel=(col == 0),
                label_fontsize=9.2,
                tick_fontsize=11,
                title_fontsize=12.5,
                min_label_pct=3.0,
            )
            _panel_tag(ax, letters[row][col])
    handles, labels = migration_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=10.8, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    save(fig, "Figure_3_reclassification")


def figure4(packs) -> None:
    cohorts = ["MIMIC-Pop", "MIMIC-Prec", "MH-MUSE"]
    thresholds = np.linspace(0.01, 0.60, 60)
    letters = [["A", "B", "C"], ["D", "E", "F"]]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.2))
    for col, cohort in enumerate(cohorts):
        ax_d, ax_c = axes[0, col], axes[1, col]
        _panel_tag(ax_d, letters[0][col])
        _panel_tag(ax_c, letters[1][col])
        y = packs[(cohort, "ResNet-50")]["y"]
        prevalence = float(y.mean())
        treat_all = prevalence - (1 - prevalence) * thresholds / (1 - thresholds)
        ax_d.plot(thresholds, np.zeros_like(thresholds), color="#444444", lw=1.0, label="Treat none")
        ax_d.plot(thresholds, np.clip(treat_all, -0.05, None), color="#888888", lw=1.0, ls=":", label="Treat all")
        xmax = 0.02
        for model, color in (("ResNet-50", BLUE), ("EfficientNetV2", CORAL)):
            pack = packs[(cohort, model)]
            nb0 = net_benefit(pack["y"], pack["p_platt"], thresholds)
            nb1 = net_benefit(pack["y"], pack["p_raco_platt"], thresholds)
            ax_d.plot(thresholds, nb0, color=color, lw=2.0, label=f"{model} Base")
            ax_d.plot(thresholds, nb1, color=color, lw=2.0, ls="--", label=f"{model} RaCo")
            x0, y0 = deciles(pack["y"], pack["p_platt"])
            x1, y1 = deciles(pack["y"], pack["p_raco_platt"])
            b0 = brier_score_loss(pack["y"], pack["p_platt"])
            b1 = brier_score_loss(pack["y"], pack["p_raco_platt"])
            ax_c.plot(x0, y0, color=color, marker="o", ms=4.8, lw=2.0, label=f"{model} Base ({b0:.3f})")
            ax_c.plot(x1, y1, color=color, marker="s", ms=4.8, lw=2.0, ls="--", label=f"{model} RaCo ({b1:.3f})")
            xmax = max(xmax, float(np.max(x0)), float(np.max(x1)), float(np.max(y0)), float(np.max(y1)))
        ax_d.set_xlim(0.01, 0.60)
        ax_d.set_ylim(-0.02, max(0.05, prevalence * 1.15))
        ax_d.set_title(f"{cohort} — Decision Curve", fontweight="bold")
        ax_c.set_title(f"{cohort} — Decile Calibration", fontweight="bold")
        ax_d.set_xlabel("Threshold probability")
        if col == 0:
            ax_d.set_ylabel("Net benefit")
        ax_d.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=9.2, loc="upper right")
        limit = min(1.0, xmax * 1.25)
        ax_c.plot([0, limit], [0, limit], color="#888888", lw=0.9, ls=":")
        ax_c.set_xlim(0, limit)
        ax_c.set_ylim(0, limit)
        ax_c.set_xlabel("Mean predicted probability")
        if col == 0:
            ax_c.set_ylabel("Observed 5-year AF rate")
        ax_c.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=9.2, loc="upper left")
    fig.tight_layout()
    save(fig, "Figure_4_decision_calibration")


def figure_s4(packs) -> None:
    """Calibration decomposition: Raw baseline, Raw RaCo-KNN, Platt baseline, Platt RaCo-KNN."""
    cohorts = ["MIMIC-Pop", "MIMIC-Prec", "MH-MUSE"]
    models = ["ResNet-50", "EfficientNetV2"]
    letters = [["A", "B", "C"], ["D", "E", "F"]]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.2))
    series = (
        ("p_raw", "Raw baseline", BLUE_SOFT, ":", "^"),
        ("p_raco_raw", "Raw RaCo-KNN", CORAL_SOFT, ":", "v"),
        ("p_platt", "Platt baseline", BLUE, "-", "o"),
        ("p_raco_platt", "Platt RaCo-KNN", CORAL, "--", "s"),
    )
    for row, model in enumerate(models):
        for col, cohort in enumerate(cohorts):
            ax = axes[row, col]
            _panel_tag(ax, letters[row][col])
            pack = packs[(cohort, model)]
            xmax = 0.02
            for key, label, color, ls, mk in series:
                x, y = deciles(pack["y"], pack[key])
                brier = brier_score_loss(pack["y"], pack[key])
                ax.plot(x, y, color=color, ls=ls, marker=mk, ms=4.6, lw=1.9, label=f"{label} ({brier:.3f})")
                xmax = max(xmax, float(np.max(x)), float(np.max(y)))
            limit = min(1.0, xmax * 1.22)
            ax.plot([0, limit], [0, limit], color="#888888", lw=0.9, ls=":")
            ax.set_xlim(0, limit)
            ax.set_ylim(0, limit)
            ax.set_title(f"{cohort}, {model}", fontweight="bold")
            ax.set_xlabel("Mean predicted probability")
            if col == 0:
                ax.set_ylabel("Observed 5-year AF rate")
            ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=9.0, loc="upper left")
    fig.tight_layout()
    save(fig, "Figure_S4_calibration_components")


def draw_figure5(summary: dict) -> None:
    cohorts = ["MIMIC-Pop", "MIMIC-Prec", "MH-MUSE"]
    models = ["ResNet-50", "EfficientNetV2"]
    letters = [["A", "B", "C"], ["D", "E", "F"]]
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.2), sharex=True, sharey="row")
    for row, model in enumerate(models):
        for col, cohort in enumerate(cohorts):
            ax = axes[row, col]
            rows = summary[f"{cohort}|{model}"]
            for i, item in enumerate(rows):
                b, blo, bhi = item["baseline"]
                c, clo, chi = item["racoknn"]
                ax.errorbar(b, i - 0.13, xerr=[[b - blo], [bhi - b]], fmt="o", color=BLUE, ms=6.5, capsize=3, lw=1.2, label="Frozen baseline" if i == 0 else None)
                ax.errorbar(c, i + 0.13, xerr=[[c - clo], [chi - c]], fmt="s", color=CORAL, ms=6.5, capsize=3, lw=1.2, label="RaCo-KNN" if i == 0 else None)
            ax.set_yticks(np.arange(len(rows)))
            if col == 0:
                ax.set_yticklabels([item["subgroup"] for item in rows])
            ax.set_ylim(len(rows) - 0.5, -0.5)
            ax.set_xlim(0.58, 1.00)
            ax.set_xticks([0.60, 0.70, 0.80, 0.90, 1.00])
            ax.set_title(f"{letters[row][col]}  {cohort}, {model}", fontweight="bold", loc="left", pad=8)
            ax.grid(axis="x", alpha=0.28)
            ax.tick_params(axis="y", length=0)
    axes[1, 1].set_xlabel("ECG-level AUROC")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    save(fig, "Figure_5_subgroups")


def figure5(packs) -> None:
    cohorts = ["MIMIC-Pop", "MIMIC-Prec", "MH-MUSE"]
    models = ["ResNet-50", "EfficientNetV2"]
    summary = {}
    for row, model in enumerate(models):
        for col, cohort in enumerate(cohorts):
            pack = packs[(cohort, model)]
            rows = []
            for name, mask in masks(pack):
                if mask.sum() < 20 or pack["y"][mask].min() == pack["y"][mask].max():
                    continue
                seed = SEED + 17 * row + 3 * col + len(name)
                b, blo, bhi = cluster_ci(pack["y"][mask], pack["p_raw"][mask], pack["subject"][mask], seed=seed)
                c, clo, chi = cluster_ci(pack["y"][mask], pack["p_raco_raw"][mask], pack["subject"][mask], seed=seed + 1)
                rows.append({"subgroup": name, "n": int(mask.sum()), "events": int(pack["y"][mask].sum()), "baseline": [b, blo, bhi], "racoknn": [c, clo, chi]})
            summary[f"{cohort}|{model}"] = rows
    (OUT / "figure_numbers.json").write_text(json.dumps(summary, indent=2))
    draw_figure5(summary)


def build_scores() -> dict:
    packs = {}
    for cohort in ("MIMIC-Pop", "MIMIC-Prec", "MH-MUSE"):
        for model in ("ResNet-50", "EfficientNetV2"):
            packs[(cohort, model)] = load_pack(cohort, model)
    return packs


def main() -> None:
    style()
    packs = build_scores()
    figure2(packs)
    figure3(packs)
    figure4(packs)
    figure_s4(packs)
    figure5(packs)


if __name__ == "__main__":
    main()
