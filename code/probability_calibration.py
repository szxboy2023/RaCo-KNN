"""Post-hoc probability calibration (Platt / temperature) on labeled calibration set."""

from __future__ import annotations

from typing import Any

import numpy as np

from eval_metrics import evaluate_model, sens_spec
from finetune.uda.tta_baselines import (
    apply_platt_scaling,
    apply_temperature_scaling,
    fit_platt_scaling,
    fit_temperature_scaling,
)


def prob_to_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float).ravel(), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def threshold_for_target_sensitivity(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    target_sensitivity: float = 0.9,
) -> float:
    """Pick threshold on calibration positives so ~``target_sensitivity`` TPR on cal set."""
    y = np.asarray(y_cal, dtype=int).ravel()
    p = np.asarray(p_cal, dtype=float).ravel()
    pos = p[y == 1]
    if pos.size == 0:
        return 0.5
    target = float(np.clip(target_sensitivity, 0.0, 1.0))
    if target >= 1.0:
        return float(np.nextafter(pos.min(), -np.inf))
    if target <= 0.0:
        return float(np.nextafter(pos.max(), np.inf))
    return float(np.quantile(pos, 1.0 - target))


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


def evaluate_at_operating_points(
    y_test: np.ndarray,
    scores: dict[str, np.ndarray],
    *,
    y_cal: np.ndarray,
    p_cal_by_method: dict[str, np.ndarray],
    operating_points: tuple[tuple[str, str, float | str], ...] = (
        ("sens_0.9", "sensitivity_0.9_on_cal", 0.9),
        ("threshold_0.5", "fixed_probability", 0.5),
    ),
) -> list[dict[str, Any]]:
    """Evaluate each score stream on test at cal-derived or fixed thresholds."""
    rows: list[dict[str, Any]] = []
    y_test = np.asarray(y_test, dtype=int).ravel()
    for method, p_test in scores.items():
        p_test = np.asarray(p_test, dtype=float).ravel()
        auroc = round(float(evaluate_model(y_test, p_test, 0.5)["auroc"]), 4)
        p_cal = np.asarray(p_cal_by_method.get(method, p_cal_by_method.get("baseline", p_test)), dtype=float)
        for op_id, op_label, op_value in operating_points:
            if op_id == "sens_0.9":
                thr = threshold_for_target_sensitivity(y_cal, p_cal, float(op_value))
                cal_sens, cal_spec = sens_spec(y_cal, p_cal, thr)
            else:
                thr = float(op_value)
                cal_sens, cal_spec = sens_spec(y_cal, p_cal, thr)
            test_sens, test_spec = sens_spec(y_test, p_test, thr)
            rows.append(
                {
                    "method": method,
                    "operating_point": op_id,
                    "operating_point_label": op_label,
                    "threshold": round(float(thr), 6),
                    "calibration_sensitivity": round(float(cal_sens), 4) if np.isfinite(cal_sens) else None,
                    "calibration_specificity": round(float(cal_spec), 4) if np.isfinite(cal_spec) else None,
                    "test_sensitivity": round(float(test_sens), 4) if np.isfinite(test_sens) else None,
                    "test_specificity": round(float(test_spec), 4) if np.isfinite(test_spec) else None,
                    "test_auroc": auroc,
                }
            )
    return rows
