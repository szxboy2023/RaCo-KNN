#!/usr/bin/env python3
"""Render revised 3-panel t-SNE supplementary figure across MIMIC-Pop, MIMIC-Prec, and MH-MUSE."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for cand in (here, *here.parents):
        if (cand / "build_cohorts.py").is_file() and (cand / "paths.py").is_file():
            return cand
    raise RuntimeError("repository root not found")


ROOT = _repo_root()
sys.path.insert(0, str(ROOT))
from paths import default_paths  # noqa: E402

_PATHS = default_paths()
sys.path.insert(0, str(ROOT / "code"))
from rs_score import compute_rationality_score  # noqa: E402

OUT = ROOT / "result"
BLUE = "#1F4E79"
CORAL = "#C65D4E"
GOLD = "#D99B26"
TEAL = "#5B9BD5"


def subsample_stratified(y: np.ndarray, rs: np.ndarray, feat: np.ndarray, max_n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    if len(y) <= max_n:
        return y, rs, feat
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n_pos = max(1, int(round(max_n * len(pos) / len(y))))
    n_neg = max_n - n_pos
    idx = np.concatenate([
        rng.choice(pos, size=min(n_pos, len(pos)), replace=False),
        rng.choice(neg, size=min(n_neg, len(neg)), replace=False),
    ])
    return y[idx], rs[idx], feat[idx]


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12.5,
            "legend.fontsize": 9.8,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    datasets = [
        (
            "A",
            "MIMIC-Pop",
            np.load(_PATHS["mimic_pop"] / "train.npy"),
            np.load(_PATHS["mimic_pop"] / "test.npy"),
            pd.read_csv(_PATHS["mimic_pop"] / "tta_test.csv")["afib_5y"].to_numpy(int),
        ),
        (
            "B",
            "MIMIC-Prec",
            np.load(_PATHS["mimic_prec"] / "train.npy"),
            np.load(_PATHS["mimic_prec"] / "test.npy"),
            pd.read_csv(_PATHS["mimic_prec"] / "tta_test.csv")["afib_5y"].to_numpy(int),
        ),
        (
            "C",
            "MH-MUSE",
            np.load(_PATHS["mimic_pop"].parent / "mh_muse" / "train.npy"),
            np.load(_PATHS["mimic_pop"].parent / "mh_muse" / "heartwise" / "metrics" / "paper_plot_data_tta.npz")["feat_test"],
            np.load(_PATHS["mimic_pop"].parent / "mh_muse" / "heartwise" / "metrics" / "paper_plot_data_tta.npz")["y_test"].astype(int),
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    for ax, (letter, title, z_ref, z_test, y_test) in zip(axes, datasets):
        rs = compute_rationality_score(z_ref, z_test)
        ys, rss, fs = subsample_stratified(y_test, rs, z_test, max_n=2000, seed=0)
        pca = PCA(n_components=20, random_state=0).fit_transform(fs)
        emb = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=0).fit_transform(pca)
        q10 = float(np.quantile(rss, 0.10))
        low = rss <= q10
        high = ~low
        pos = ys == 1
        neg = ~pos

        ax.scatter(emb[neg & high, 0], emb[neg & high, 1], c=BLUE, s=9, alpha=0.45, edgecolors="none", label="AF-free, high R (>Q10)")
        ax.scatter(emb[neg & low, 0], emb[neg & low, 1], c=TEAL, s=15, marker="^", alpha=0.75, edgecolors="none", label="AF-free, low R (≤Q10)")
        ax.scatter(emb[pos & high, 0], emb[pos & high, 1], c=CORAL, s=12, alpha=0.72, edgecolors="none", label="Incident AF, high R (>Q10)")
        ax.scatter(emb[pos & low, 0], emb[pos & low, 1], c=GOLD, s=20, marker="D", alpha=0.88, edgecolors="none", label="Incident AF, low R (≤Q10)")
        ax.text(-0.11, 1.07, letter, transform=ax.transAxes, fontsize=13.5, fontweight="bold", va="top", ha="left")
        ax.set_title(f"{title} (n={len(ys):,})", fontweight="bold")
        ax.set_xlabel("t-SNE dimension 1")
        if letter == "A":
            ax.set_ylabel("t-SNE dimension 2")
        ax.grid(alpha=0.18)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=10.2, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "Figure_S5_tsne.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "Figure_S5_tsne.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote Figure_S5_tsne")


if __name__ == "__main__":
    main()
