"""Figures 1–5 and S3 (calibration components) from the DeepECG-test cohorts.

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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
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
_K = int(_CFG["fusion"]["knn_k"])
_ALPHA = float(_CFG["fusion"]["alpha"])
_BETA = float(_CFG["fusion"]["beta"])
_P99 = float(_CFG["reliability"]["calibrate_percentile"])
_SHRINK = float(_CFG["reliability"]["covariance_shrinkage"])


def _shown(value: float) -> str:
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return str(number)


BLUE = "#1F4E79"
CORAL = "#C65D4E"
BLUE_SOFT = "#6C9AC3"
CORAL_SOFT = "#DF9386"
SLATE = "#334155"
BORDER = "#64748B"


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


def _draw_box(ax, x, y, w, h, text, fc="#F8FAFC", ec=BORDER, lw=1.1, fontsize=9.2, bold_first=False, align="center"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    if bold_first and "\n" in text:
        first, rest = text.split("\n", 1)
        ax.text(
            x + w / 2,
            y + h - 0.022 if h > 0.08 else y + h * 0.68,
            first,
            ha="center",
            va="center",
            fontsize=fontsize + 0.3,
            fontweight="bold",
            color="#0F172A",
        )
        ax.text(
            x + w / 2 if align == "center" else x + 0.012,
            y + (h - 0.024) * 0.44 if h > 0.08 else y + h * 0.28,
            rest,
            ha=align,
            va="center",
            fontsize=fontsize - 0.3,
            color="#1E293B",
            linespacing=1.22,
        )
    else:
        ax.text(
            x + (w / 2 if align == "center" else 0.012),
            y + h / 2,
            text,
            ha=align,
            va="center",
            fontsize=fontsize,
            color="#0F172A",
            linespacing=1.24,
        )


def _arrow(ax, x0, y0, x1, y1, color="#475569", lw=1.15):
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color,
        linewidth=lw,
        mutation_scale=1.0,
    )
    ax.add_patch(arr)


def figure1() -> None:
    """Two-panel Figure 1: (A) Revised cohort construction & splits; (B) Simplified RaCo-KNN workflow."""
    fig = plt.figure(figsize=(13.6, 8.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.22, 0.88], hspace=0.14)

    # Panel A: Cohort selection flowchart
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    ax_a.axis("off")
    ax_a.text(0.0, 0.985, "A. Validation Cohort Derivation and Patient-Disjoint Partitions", fontsize=12.5, fontweight="bold", va="top", color="#0F172A")

    # Left: MIMIC-IV source
    _draw_box(
        ax_a, 0.015, 0.80, 0.59, 0.13,
        "MIMIC-IV v2.2 & MIMIC-IV-ECG Source Pool\n800,035 12-lead ECG recordings from 161,352 unique adult patients",
        fc="#EFF6FF", ec=BLUE, lw=1.3, fontsize=9.4, bold_first=True,
    )
    _arrow(ax_a, 0.31, 0.80, 0.31, 0.72)

    # Exclusion box for MIMIC
    _draw_box(
        ax_a, 0.34, 0.555, 0.275, 0.195,
        "Excluded before evaluation:\n• DeepECG-SSL pretraining split\n  (254,778 ECGs; 64,231 patients)\n• Non-sinus rhythm, age <18 y,\n  prior/index AF, or unreadable trace",
        fc="#FFF7ED", ec="#C2410C", lw=1.0, fontsize=8.5, bold_first=True, align="left",
    )
    _arrow(ax_a, 0.31, 0.755, 0.34, 0.655, color="#C2410C", lw=1.0)

    # Split to MIMIC-Pop and MIMIC-Prec
    ax_a.plot([0.155, 0.465], [0.515, 0.515], color="#475569", lw=1.15)
    ax_a.plot([0.31, 0.31], [0.72, 0.515], color="#475569", lw=1.15)
    _arrow(ax_a, 0.155, 0.515, 0.155, 0.465)
    _arrow(ax_a, 0.465, 0.515, 0.465, 0.465)

    _draw_box(
        ax_a, 0.015, 0.31, 0.28, 0.15,
        "MIMIC-Pop (Acquisition-Time Rule)\n302,959 ECGs (92,298 patients)\nNo post-ECG follow-up filter;\nDeepECG train excluded",
        fc="#F1F5F9", ec=BLUE, lw=1.15, fontsize=8.6, bold_first=True,
    )
    _draw_box(
        ax_a, 0.325, 0.31, 0.28, 0.15,
        "MIMIC-Prec (5-Year Window Rule)\n45,832 ECGs (18,841 patients)\nConfirmed ≥5-y AF-free follow-up or\nincident AF ≤5 y; DeepECG test only",
        fc="#F1F5F9", ec=BLUE, lw=1.15, fontsize=8.6, bold_first=True,
    )

    # Three partitions under MIMIC-Pop
    for i, (title, body, fc_c) in enumerate([
        ("Unlabeled Adaptation", "211,566 ECGs\n(58,682 pts)", "#F8FAFC"),
        ("Labeled Calibration", "918 ECGs\n(333 pts; 8.6% AF)", "#F0FDF4"),
        ("Labeled Test Set", "90,475 ECGs\n(33,283 pts; 9.6% AF)", "#EFF6FF"),
    ]):
        bx = 0.010 + i * 0.098
        _arrow(ax_a, 0.155, 0.31, bx + 0.046, 0.21)
        _draw_box(ax_a, bx, 0.03, 0.093, 0.175, f"{title}\n{body}", fc=fc_c, ec=BORDER, fontsize=7.8, bold_first=True)

    # Three partitions under MIMIC-Prec
    for i, (title, body, fc_c) in enumerate([
        ("Unlabeled Adaptation", "22,403 ECGs\n(9,240 pts)", "#F8FAFC"),
        ("Labeled Calibration", "721 ECGs\n(292 pts; 30.2% AF)", "#F0FDF4"),
        ("Labeled Test Set", "22,708 ECGs\n(9,309 pts; 28.7% AF)", "#EFF6FF"),
    ]):
        bx = 0.320 + i * 0.098
        _arrow(ax_a, 0.465, 0.31, bx + 0.046, 0.21)
        _draw_box(ax_a, bx, 0.03, 0.093, 0.175, f"{title}\n{body}", fc=fc_c, ec=BORDER, fontsize=7.8, bold_first=True)

    # Vertical divider
    ax_a.plot([0.635, 0.635], [0.03, 0.94], color="#CBD5E1", lw=1.0, ls="--")

    # Right: MH-MUSE source
    _draw_box(
        ax_a, 0.66, 0.80, 0.325, 0.13,
        "MH-MUSE External Source Pool\n8,040 12-lead ECGs from 4,998 patients (Shanghai, 2009–2023)",
        fc="#FEF2F2", ec=CORAL, lw=1.3, fontsize=9.1, bold_first=True,
    )
    _arrow(ax_a, 0.822, 0.80, 0.822, 0.465)
    _draw_box(
        ax_a, 0.68, 0.565, 0.285, 0.18,
        "Excluded (2,791 ECGs):\n• Missing patient ID (37 ECGs)\n• Recorded >5 y before AF (1,080 ECGs)\n• Follow-up <5 y or ambiguous (1,674 ECGs)",
        fc="#FFF7ED", ec="#C2410C", lw=1.0, fontsize=8.4, bold_first=True, align="left",
    )
    _draw_box(
        ax_a, 0.66, 0.31, 0.325, 0.15,
        "MH-MUSE Analytical Cohort\n5,249 sinus-rhythm ECGs (4,101 patients)\nPatient-disjoint adaptation, calibration, and test splits",
        fc="#F1F5F9", ec=CORAL, lw=1.15, fontsize=8.6, bold_first=True,
    )
    for i, (title, body, fc_c) in enumerate([
        ("Unlabeled Adaptation", "2,751 ECGs\n(2,445 pts)", "#F8FAFC"),
        ("Labeled Calibration", "502 ECGs\n(350 pts; 50.2% AF)", "#F0FDF4"),
        ("Labeled Test Set", "1,996 ECGs\n(1,306 pts; 45.0% AF)", "#FEF2F2"),
    ]):
        bx = 0.655 + i * 0.112
        _arrow(ax_a, 0.822, 0.31, bx + 0.053, 0.21)
        _draw_box(ax_a, bx, 0.03, 0.106, 0.175, f"{title}\n{body}", fc=fc_c, ec=BORDER, fontsize=7.9, bold_first=True)

    # Panel B: Simplified RaCo-KNN Inference & Post-Hoc Calibration Workflow
    ax_b = fig.add_subplot(gs[1])
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(0, 1)
    ax_b.axis("off")
    ax_b.text(0.0, 0.97, "B. Simplified RaCo-KNN Source-Free Inference and Decoupled Calibration Workflow", fontsize=12.5, fontweight="bold", va="top", color="#0F172A")

    # Stage 1: Inputs & Frozen backbones
    _draw_box(
        ax_b, 0.015, 0.54, 0.18, 0.32,
        "Unlabeled Site Repository\n(No outcome labels used)\nStore frozen z_i (768-D)\nand frozen p_i for each ECG",
        fc="#F8FAFC", ec=BORDER, lw=1.15, fontsize=8.6, bold_first=True,
    )
    _draw_box(
        ax_b, 0.015, 0.12, 0.18, 0.32,
        "Query Sinus ECG x\nProcessed once by frozen:\n1) Specialist model → p\n2) DeepECG-SSL → z (768-D)",
        fc="#EFF6FF", ec=BLUE, lw=1.2, fontsize=8.6, bold_first=True,
    )
    _arrow(ax_b, 0.195, 0.70, 0.24, 0.70)
    _arrow(ax_b, 0.195, 0.28, 0.24, 0.28)
    _arrow(ax_b, 0.195, 0.64, 0.24, 0.48)
    _arrow(ax_b, 0.195, 0.34, 0.24, 0.66)

    # Stage 2: Three signals
    _draw_box(
        ax_b, 0.24, 0.64, 0.23, 0.23,
        f"Neighborhood Consensus (p_kNN)\nEuclidean k={_K} nearest repository\nECGs in SSL space; mean frozen p_i",
        fc="#F1F5F9", ec=BLUE, lw=1.1, fontsize=8.5, bold_first=True,
    )
    _draw_box(
        ax_b, 0.24, 0.36, 0.23, 0.23,
        f"Mahalanobis Reliability R(z)\nd_M(z) to repository (μ, Σ_{_shown(_SHRINK)});\nR(z) = clip(1 − d_M / d_{_shown(_P99)}, 0, 1)",
        fc="#F1F5F9", ec=BLUE, lw=1.1, fontsize=8.5, bold_first=True,
    )
    _draw_box(
        ax_b, 0.24, 0.08, 0.23, 0.23,
        "Predictive Confidence C(p)\nOne minus binary Shannon entropy:\nC(p) = 1 − H_2(p)  ∈ [0, 1]",
        fc="#F1F5F9", ec=BLUE, lw=1.1, fontsize=8.5, bold_first=True,
    )

    _arrow(ax_b, 0.47, 0.75, 0.52, 0.56)
    _arrow(ax_b, 0.47, 0.475, 0.52, 0.475)
    _arrow(ax_b, 0.47, 0.195, 0.52, 0.39)

    # Stage 3: Adaptive Fusion (Label-Free Ranking)
    _draw_box(
        ax_b, 0.52, 0.22, 0.225, 0.54,
        "Reliability-Aware Gated Fusion\n(Zero target labels; weights fixed)\n\n"
        "w = σ(α(R − 0.5) + β(C − 0.5))\n"
        "p_raco = w · p + (1 − w) · p_kNN\n"
        f"(α = {_shown(_ALPHA)}, β = {_shown(_BETA)}, k = {_K})\n\n"
        "Used directly for AUROC / AUPRC",
        fc="#FEF2F2", ec=CORAL, lw=1.3, fontsize=8.5, bold_first=True,
    )
    _arrow(ax_b, 0.745, 0.49, 0.79, 0.49)

    # Stage 4: Decoupled Post-Hoc Calibration
    _draw_box(
        ax_b, 0.79, 0.22, 0.195, 0.54,
        "Decoupled Post-Hoc Stage\n(Small Labeled Calibration Set)\n\n"
        "• Separate Platt scaling fit for\n  baseline and RaCo-KNN\n"
        "• Freeze calibration Youden\n  threshold → Test-set Brier,\n  DCA, Sens / Spec / F1",
        fc="#F0FDF4", ec="#15803D", lw=1.2, fontsize=8.4, bold_first=True,
    )

    save(fig, "Figure_1_workflow_cohorts")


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
    figure1()
    figure2(packs)
    figure3(packs)
    figure4(packs)
    figure_s4(packs)
    figure5(packs)


if __name__ == "__main__":
    main()
