#!/usr/bin/env python3
"""Score a cohort CSV with EfficientNetV2.

Stored base64 values are microvolts. They are divided by 1000 and then
multiplied by 1/0.0048. The output CSV has file_name and pred, in the same
row order as the input table.
"""

from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jit_afib_backend import jit_forward_logits, load_jit_afib_model  # noqa: E402


def load_signal(path: Path) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(path.read_text()), dtype=np.float32).copy().reshape(-1, 12)
    if arr.shape != (2500, 12):
        raise ValueError(f"{path.name} has shape {arr.shape}; expected (2500, 12)")
    return arr


def main() -> None:
    parser = argparse.ArgumentParser(description="EfficientNetV2 inference on base64 ECG files.")
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--signals-dir", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "efficientnetv2_afib_5y" / "afib_5y.pt")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    import torch

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_jit_afib_model(str(args.weights), device)
    table = pd.read_csv(args.csv)
    preds: list[float] = []
    batch: list[np.ndarray] = []

    def flush() -> None:
        if not batch:
            return
        x = torch.from_numpy(np.stack([row.T for row in batch], axis=0)).to(device)
        logit = jit_forward_logits(model, x, signal_domain="mimic_uv")
        preds.extend(torch.sigmoid(logit).detach().cpu().numpy().reshape(-1).tolist())
        batch.clear()

    for name in table["file_name"].astype(str):
        batch.append(load_signal(args.signals_dir / name))
        if len(batch) >= args.batch_size:
            flush()
    flush()
    if len(preds) != len(table):
        raise SystemExit(f"scored {len(preds)} rows from {len(table)}")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"file_name": table["file_name"], "pred": preds}).to_csv(args.output_csv, index=False)
    print(f"wrote {args.output_csv} n={len(preds)}", flush=True)


if __name__ == "__main__":
    main()
