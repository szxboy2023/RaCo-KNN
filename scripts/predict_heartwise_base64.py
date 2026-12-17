#!/usr/bin/env python3
"""Run the HeartWise ECG-AI AF model on stored .base64 ECG signals.

This avoids creating HeartWise-style full-size NPY files. The MIMIC .base64
files produced by build_heartwise_mimic_testset.py are already downsampled to
2500 samples and reordered to the model lead order, so this script only applies
the HeartWise MIMIC normalization before TensorFlow inference.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from heartwise_tta_views import average_multiview_predictions  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HeartWise inference on stored base64 ECG files.")
    parser.add_argument("--csv", required=True, type=Path, help="CSV with file_name or afib_ecg_file_name.")
    parser.add_argument("--signals-dir", required=True, type=Path, help="Directory containing .base64 ECG files.")
    parser.add_argument("--output-csv", required=True, type=Path, help="Output CSV with file_name,pred.")
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "weights" / "heartwise_ecgAI_AF_MHI",
        help="Directory containing best_model.h5 and config.json, or download target.",
    )
    parser.add_argument(
        "--dataset",
        choices=["MHI", "MIMIC", "preprocessed", "mhi", "mimic"],
        default="MIMIC",
        help=(
            "Input signal domain for normalization. MHI and MIMIC use config.json stats for raw MUSE "
            "or MIMIC microvolt waveforms. preprocessed skips the z-score because the files are already scaled."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--raw-mimic-order",
        action="store_true",
        help="Input base64 is still in raw MIMIC order I,II,III,aVR,aVF,aVL,...; swap aVF/aVL before inference.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test row limit.")
    parser.add_argument(
        "--multiview",
        action="store_true",
        help="Average predictions over ECG TTA views (same views as EfficientNet JIT multiview baseline).",
    )
    return parser.parse_args()


def input_file_names(csv_path: Path, limit: int | None) -> list[str]:
    df = pd.read_csv(csv_path)
    if "file_name" in df.columns:
        names = df["file_name"]
    elif "afib_ecg_file_name" in df.columns:
        names = df["afib_ecg_file_name"]
    else:
        raise ValueError(f"{csv_path} must contain file_name or afib_ecg_file_name.")
    names = names.dropna().astype(str).tolist()
    return names[:limit] if limit is not None else names


def ensure_weights(weights_dir: Path) -> None:
    if (weights_dir / "best_model.h5").exists() and (weights_dir / "config.json").exists():
        return
    from huggingface_hub import snapshot_download

    weights_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id="heartwise/ecgAI_AF_MHI", local_dir=str(weights_dir))


def load_base64_signal(path: Path, *, raw_mimic_order: bool, mean: float, std: float) -> np.ndarray:
    payload = path.read_text()
    arr = np.frombuffer(base64.b64decode(payload), dtype=np.float32).copy().reshape(-1, 12)
    if arr.shape[0] != 2500:
        if arr.shape[0] < 2500:
            raise ValueError(f"{path} is too short: {arr.shape}")
        step = arr.shape[0] // 2500
        arr = arr[::step, :][:2500, :]
    if raw_mimic_order:
        arr[:, [4, 5]] = arr[:, [5, 4]]
    return ((arr - mean) / std).astype(np.float32)


def iter_batches(names: list[str], signals_dir: Path, batch_size: int, raw_mimic_order: bool, mean: float, std: float):
    batch_x: list[np.ndarray] = []
    batch_names: list[str] = []
    for name in tqdm(names, desc="Loading ECG batches"):
        path = signals_dir / name
        try:
            arr = load_base64_signal(path, raw_mimic_order=raw_mimic_order, mean=mean, std=std)
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: failed to load {path}: {exc}", flush=True)
            continue
        batch_x.append(arr)
        batch_names.append(name)
        if len(batch_x) >= batch_size:
            yield batch_names, np.stack(batch_x, axis=0)
            batch_x = []
            batch_names = []
    if batch_x:
        yield batch_names, np.stack(batch_x, axis=0)


def _load_heartwise_model(weights_dir: Path):
    try:
        import tensorflow_addons as tfa
        from tensorflow.keras.models import load_model
    except ImportError as exc:
        raise SystemExit(
            "HeartWise inference requires tensorflow==2.13 and tensorflow-addons.\n"
            "Use the Python 3.9 environment from requirements-resnet50.txt:\n"
            "  python3.9 scripts/predict_heartwise_base64.py ...\n"
            f"Original error: {exc}"
        ) from exc

    import tensorflow as tf

    if not tf.__version__.startswith("2.13"):
        raise SystemExit(
            f"HeartWise best_model.h5 needs TensorFlow 2.13, but found {tf.__version__}.\n"
            "Use the Python 3.9 environment from requirements-resnet50.txt: python3.9 scripts/predict_heartwise_base64.py ..."
        )

    return load_model, tfa


def main() -> None:
    args = parse_args()
    ensure_weights(args.weights_dir)

    load_model, tfa = _load_heartwise_model(args.weights_dir)

    with (args.weights_dir / "config.json").open() as f:
        config = json.load(f)
    dataset_key = args.dataset.upper()
    if dataset_key == "PREPROCESSED":
        mean, std = 0.0, 1.0
        print(
            "HeartWise normalization: dataset=preprocessed (identity; signals already scaled)",
            flush=True,
        )
    else:
        if dataset_key not in config:
            raise ValueError(f"config.json missing {dataset_key!r} stats; keys={list(config)}")
        mean = float(config[dataset_key]["mean"])
        std = float(config[dataset_key]["std"])
        print(f"HeartWise normalization: dataset={dataset_key} mean={mean} std={std}", flush=True)

    model = load_model(
        args.weights_dir / "best_model.h5",
        custom_objects={"Addons>F1Score": tfa.metrics.F1Score},
    )

    names = input_file_names(args.csv, args.limit)
    rows = []
    for batch_names, batch_x in iter_batches(
        names,
        args.signals_dir,
        args.batch_size,
        args.raw_mimic_order,
        mean,
        std,
    ):
        if args.multiview:
            pred = average_multiview_predictions(model, batch_x)
        else:
            pred = model(batch_x, training=False).numpy().reshape(-1)
        rows.extend({"file_name": name, "pred": float(value)} for name, value in zip(batch_names, pred))

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_csv, index=False)
    print(f"Saved {len(rows)} predictions to {args.output_csv}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()
