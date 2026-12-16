#!/usr/bin/env python3
"""Write DeepECG-SSL embeddings for one cohort.

The stored base64 array is transposed to (12, 2500) and passed to the encoder
with no further gain. Outputs are train.npy, test.npy, and calibrate.npy in
the cohort directory. Neighbor search uses all three.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SPLITS = (
    ("tta_train_unlabeled.csv", "train.npy"),
    ("tta_test.csv", "test.npy"),
    ("tta_calibrate.csv", "calibrate.npy"),
)


def load_ssl_model(checkpoint: Path, fairseq_dir: Path, device: torch.device):
    module_path = fairseq_dir / "utils" / "checkpoint_utils.py"
    if not module_path.is_file():
        raise SystemExit(f"DeepECG-SSL checkout not found: {module_path}")
    spec = importlib.util.spec_from_file_location("checkpoint_utils", module_path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model, _, _ = module.load_model_and_task(str(checkpoint), arg_overrides={})
    model.eval().to(device)
    for param in model.parameters():
        param.requires_grad = False
    return model


def load_base64(path: Path) -> torch.Tensor:
    arr = np.frombuffer(base64.b64decode(path.read_text()), dtype=np.float32).copy().reshape(-1, 12)
    if arr.shape != (2500, 12):
        raise ValueError(f"{path.name} has shape {arr.shape}; expected (2500, 12)")
    return torch.from_numpy(arr.T.copy())


def extract_split(model, cohort_dir: Path, signals_dir: Path, csv_name: str, out_name: str, batch_size: int, device) -> None:
    table = pd.read_csv(cohort_dir / csv_name)
    chunks = []
    batch: list[torch.Tensor] = []

    def flush() -> None:
        if not batch:
            return
        x = torch.stack(batch, dim=0).to(device)
        with torch.inference_mode():
            feat = model.extract_features(x, padding_mask=None, mask=False)["x"]
        chunks.append(feat.mean(1).float().cpu().numpy())
        batch.clear()

    for name in table["file_name"].astype(str):
        batch.append(load_base64(signals_dir / name))
        if len(batch) >= batch_size:
            flush()
    flush()
    arr = np.vstack(chunks).astype(np.float32)
    if arr.shape != (len(table), 768):
        raise SystemExit(f"{csv_name} embeddings have shape {arr.shape}")
    np.save(cohort_dir / out_name, arr)
    print(f"wrote {cohort_dir / out_name} {arr.shape}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract DeepECG-SSL embeddings for a cohort.")
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--signals-dir", type=Path, default=ROOT / "originbase64_mimic")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "weights" / "SSL_Pretrained_model" / "SSL_pretrained.pt")
    parser.add_argument("--fairseq-dir", type=Path, default=ROOT / "fairseq_signals")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device_name = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    model = load_ssl_model(args.checkpoint, args.fairseq_dir, device)
    for csv_name, out_name in SPLITS:
        extract_split(model, args.cohort_dir, args.signals_dir, csv_name, out_name, args.batch_size, device)


if __name__ == "__main__":
    main()
