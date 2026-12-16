"""EfficientNetV2 inference through torch.jit.load."""

from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from ecg_signal_scale import MHI_FACTOR, scale_for_model_input


def resolve_jit_path(path: str) -> str:
    path = os.path.expanduser(str(path).strip())
    if os.path.isfile(path):
        return os.path.normpath(path)
    raise FileNotFoundError(f"JIT model not found: {path!r}")


def load_jit_afib_model(jit_path: str, device: torch.device | str) -> torch.jit.ScriptModule:
    model = torch.jit.load(resolve_jit_path(jit_path), map_location=device)
    model.eval()
    return model


@torch.no_grad()
def jit_forward_logits(
    jit_model: torch.jit.ScriptModule,
    batch_bt: torch.Tensor,
    mhi_factor: float = MHI_FACTOR,
    *,
    signal_domain: str | None = None,
    amplitude_scale: float | None = None,
) -> torch.Tensor:
    """batch_bt is (batch, 12, time)."""
    x = scale_for_model_input(
        batch_bt,
        signal_domain=signal_domain,
        amplitude_scale=amplitude_scale,
        mhi_factor=mhi_factor,
    )
    logit = jit_model(x)
    if logit.dim() > 1:
        logit = logit.squeeze(-1)
    return logit


@torch.no_grad()
def run_jit_over_loader(
    jit_model: torch.jit.ScriptModule,
    loader: DataLoader,
    device: torch.device,
    mhi_factor: float = MHI_FACTOR,
    with_label: bool = False,
    *,
    signal_domain: str | None = None,
    amplitude_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    logits_list: list[float] = []
    probs_list: list[float] = []
    labels_list: list[float] = []
    jit_model.eval()
    for batch in loader:
        if with_label:
            x, y = batch
            labels_list.extend(y.detach().cpu().numpy().reshape(-1).tolist())
        else:
            x = batch
        logit = jit_forward_logits(
            jit_model,
            x.to(device),
            mhi_factor,
            signal_domain=signal_domain,
            amplitude_scale=amplitude_scale,
        )
        pr = torch.sigmoid(logit)
        logits_list.extend(logit.detach().cpu().numpy().reshape(-1).tolist())
        probs_list.extend(pr.detach().cpu().numpy().reshape(-1).tolist())
    y_arr = np.array(labels_list, dtype=int) if with_label else None
    return np.asarray(probs_list, dtype=float), np.asarray(logits_list, dtype=float), y_arr
