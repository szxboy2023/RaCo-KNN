"""Post-hoc probability calibration (Platt / temperature) on a labeled calibration set."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression


def prob_to_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float).ravel(), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _binary_nll(logits: np.ndarray, y: np.ndarray, temperature: float) -> float:
    z = np.asarray(logits, dtype=float) / max(temperature, 1e-6)
    p = 1.0 / (1.0 + np.exp(-z))
    p = np.clip(p, 1e-8, 1.0 - 1e-8)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def fit_temperature_scaling(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Single temperature minimizing negative log likelihood on the calibration set."""
    logits_val = np.asarray(logits_val, dtype=float).ravel()
    y_val = np.asarray(y_val, dtype=int).ravel()
    res = minimize_scalar(lambda t: _binary_nll(logits_val, y_val, t), bounds=(0.05, 20.0), method="bounded")
    return float(max(res.x, 1e-3))


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = np.asarray(logits, dtype=float) / max(float(temperature), 1e-6)
    return 1.0 / (1.0 + np.exp(-z))


def fit_platt_scaling(logits_val: np.ndarray, y_val: np.ndarray) -> tuple[float, float]:
    """Platt scaling: sigmoid(a * logit + b), fit on the calibration set."""
    x = np.asarray(logits_val, dtype=float).reshape(-1, 1)
    y = np.asarray(y_val, dtype=int).ravel()
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    lr.fit(x, y)
    return float(lr.coef_.ravel()[0]), float(lr.intercept_.ravel()[0])


def apply_platt_scaling(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    z = a * np.asarray(logits, dtype=float) + b
    return 1.0 / (1.0 + np.exp(-z))


def fit_platt_and_temperature(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
) -> dict[str, Any]:
    logits_cal = prob_to_logit(p_cal)
    temperature = fit_temperature_scaling(logits_cal, y_cal)
    platt_a, platt_b = fit_platt_scaling(logits_cal, y_cal)
    return {
        "temperature": float(temperature),
        "platt_a": float(platt_a),
        "platt_b": float(platt_b),
    }


def apply_platt_and_temperature(
    p: np.ndarray,
    *,
    temperature: float,
    platt_a: float,
    platt_b: float,
) -> tuple[np.ndarray, np.ndarray]:
    logits = prob_to_logit(p)
    p_temp = apply_temperature_scaling(logits, temperature)
    p_platt = apply_platt_scaling(logits, platt_a, platt_b)
    return np.asarray(p_temp, dtype=float), np.asarray(p_platt, dtype=float)
