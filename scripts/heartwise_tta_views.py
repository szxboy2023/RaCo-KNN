"""Numpy ECG test-time views for HeartWise (mirrors finetune/uda/tta_baselines.py)."""

from __future__ import annotations

from typing import Callable

import numpy as np

ViewFn = Callable[[np.ndarray], np.ndarray]


def _scale_amplitude(x: np.ndarray, factor: float) -> np.ndarray:
    return x * factor


def _add_gaussian_noise(x: np.ndarray, rel_std: float, rng: np.random.Generator) -> np.ndarray:
    std = x.astype(np.float32).std(axis=1, keepdims=True).clip(min=1e-6)
    noise = rng.standard_normal(x.shape).astype(np.float32)
    return x + noise * (rel_std * std)


def _time_roll(x: np.ndarray, frac: float) -> np.ndarray:
    shift = int(round(x.shape[1] * frac))
    if shift == 0:
        return x
    return np.roll(x, shift, axis=1)


def default_heartwise_tta_views(seed: int = 0) -> list[tuple[str, ViewFn]]:
    rng = np.random.default_rng(seed)

    def noise_view(x: np.ndarray) -> np.ndarray:
        return _add_gaussian_noise(x, rel_std=0.02, rng=rng)

    return [
        ("identity", lambda x: x),
        ("amp_0.95", lambda x: _scale_amplitude(x, 0.95)),
        ("amp_1.05", lambda x: _scale_amplitude(x, 1.05)),
        ("noise_2pct", noise_view),
        ("shift_m2pct", lambda x: _time_roll(x, -0.02)),
        ("shift_p2pct", lambda x: _time_roll(x, 0.02)),
    ]


def average_multiview_predictions(model, batch_x: np.ndarray, *, seed: int = 0) -> np.ndarray:
    """Average HeartWise outputs over TTA views. batch_x: (B, T, C)."""
    views = default_heartwise_tta_views(seed=seed)
    preds = []
    for _name, view_fn in views:
        x_view = view_fn(batch_x.astype(np.float32, copy=False))
        preds.append(model(x_view, training=False).numpy().reshape(-1))
    return np.mean(preds, axis=0)
