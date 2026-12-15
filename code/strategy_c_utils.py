"""Shared Strategy-C (RaCo-KNN) fusion: P99 RS + entropy confidence + kNN blend."""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

from racoknn_config import load_config


def entropy_confidence(p: np.ndarray, eps: float | None = None) -> np.ndarray:
    if eps is None:
        eps = float(load_config()["confidence"]["eps"])
    """High when model probability is decisive (1 - normalized binary entropy)."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    ent = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    return 1.0 - ent / np.log(2.0)


def apply_strategy_c(
    p_s: np.ndarray,
    rs: np.ndarray,
    conf: np.ndarray,
    p_knn: np.ndarray,
    alpha: float | None = None,
    beta: float | None = None,
) -> np.ndarray:
    """Dual confidence fusion: w·p_S + (1-w)·p_kNN with w = σ(α(RS-c) + β(conf-c))."""
    fusion = load_config()["fusion"]
    if alpha is None:
        alpha = float(fusion["alpha"])
    if beta is None:
        beta = float(fusion["beta"])
    center = float(fusion["gate_center"])
    z = alpha * (np.asarray(rs, dtype=float) - center) + beta * (np.asarray(conf, dtype=float) - center)
    w = 1.0 / (1.0 + np.exp(-z))
    return np.clip(
        w * np.asarray(p_s, dtype=float) + (1.0 - w) * np.asarray(p_knn, dtype=float),
        0.0,
        1.0,
    )


def knn_smooth_probs(
    feat_ref: np.ndarray,
    p_ref: np.ndarray,
    feat_query: np.ndarray,
    k: int | None = None,
) -> np.ndarray:
    """Mean specialist probability over k nearest neighbors in SSL feature space."""
    if k is None:
        k = int(load_config()["fusion"]["knn_k"])
    k = min(int(k), max(1, len(feat_ref)))
    nn = NearestNeighbors(n_neighbors=k).fit(feat_ref)
    idx = nn.kneighbors(feat_query, return_distance=False)
    return np.array([float(np.mean(p_ref[row])) for row in idx], dtype=float)


def stable_rationality_scores(feat_train: np.ndarray, feat_query: np.ndarray) -> np.ndarray:
    """P99 Mahalanobis RS in [0, 1]; reference pool = unlabeled adapt set only."""
    from rs_score import compute_rationality_score

    return np.asarray(compute_rationality_score(feat_train, feat_query), dtype=float)


def strategy_c_predictions(
    feat_train: np.ndarray,
    feat_test: np.ndarray,
    p_train: np.ndarray,
    p_test: np.ndarray,
    *,
    knn_k: int | None = None,
    alpha: float | None = None,
    beta: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (p_corr, rs, conf, p_knn) using the canonical ablation-aligned pipeline."""
    rs = stable_rationality_scores(feat_train, feat_test)
    conf = entropy_confidence(p_test)
    p_knn = knn_smooth_probs(feat_train, p_train, feat_test, knn_k)
    p_corr = apply_strategy_c(p_test, rs, conf, p_knn, alpha, beta)
    return p_corr, rs, conf, p_knn
