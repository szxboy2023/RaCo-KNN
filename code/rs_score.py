"""Rationality score (RS) from SSL features via Mahalanobis distance."""

from __future__ import annotations

import numpy as np


def compute_rationality_score(
    feat_train: np.ndarray,
    feat_test: np.ndarray,
    calibrate_percentile: float = 99.0,
    cov_shrink: float = 0.01,
) -> np.ndarray:
    """
    Map Mahalanobis distance to RS in [0, 1] using training-set percentile calibration.

    RS is high when the test embedding is close to the unlabeled training distribution.
    Calibration uses only feat_train (no test leakage).
    """
    mean = feat_train.mean(axis=0)
    cov = np.cov(feat_train - mean, rowvar=False) + cov_shrink * np.eye(feat_train.shape[1])
    inv_cov = np.linalg.inv(cov)

    md_train = ((feat_train - mean) @ inv_cov * (feat_train - mean)).sum(axis=1)
    md_test = ((feat_test - mean) @ inv_cov * (feat_test - mean)).sum(axis=1)

    max_md = float(np.percentile(md_train, calibrate_percentile))
    if max_md <= 0:
        max_md = 1.0

    md_test_clipped = np.clip(md_test, 0.0, max_md)
    return np.clip(1.0 - md_test_clipped / max_md, 0.0, 1.0)
