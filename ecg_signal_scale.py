"""Amplitude calibration before the EfficientNetV2 training-time scale (× 1/0.0048)."""

from __future__ import annotations

import torch

MHI_FACTOR = 1.0 / 0.0048

# Stored MIMIC base64 values are microvolts. Divide by 1000 before the MHI scale.
MIMIC_UV_TO_MHI_AMPLITUDE = 0.001


def scale_for_model_input(
    x: torch.Tensor,
    *,
    signal_domain: str | None = None,
    amplitude_scale: float | None = None,
    mhi_factor: float = MHI_FACTOR,
) -> torch.Tensor:
    if amplitude_scale is not None:
        x = x * amplitude_scale
    elif signal_domain in ("mimic_uv", "mimic"):
        x = x * MIMIC_UV_TO_MHI_AMPLITUDE
    elif signal_domain in (None, "", "mhi"):
        pass
    else:
        raise ValueError(f"Unknown signal_domain: {signal_domain!r} (use mhi or mimic_uv)")
    return x * mhi_factor
