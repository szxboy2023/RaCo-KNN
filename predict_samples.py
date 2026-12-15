#!/usr/bin/env python3
"""Score sample_*.base64 with EfficientNetV2 and HeartWise ResNet-50."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
from pathlib import Path

import numpy as np

RELEASE = Path(__file__).resolve().parent
REPO = RELEASE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_SAMPLES = RELEASE / "examples" / "mimic_samples"
DEFAULT_JIT = REPO / "weights" / "efficientnetv2_afib_5y" / "afib_5y.pt"
DEFAULT_HEARTWISE = REPO / "weights" / "heartwise_ecgAI_AF_MHI"
HF_JIT_REPO = "heartwise/EfficientNetV2_AFIB_5y"
HF_RESNET_REPO = "heartwise/ecgAI_AF_MHI"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score MIMIC sample traces")
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--jit-path", type=Path, default=DEFAULT_JIT)
    parser.add_argument("--heartwise-dir", type=Path, default=DEFAULT_HEARTWISE)
    parser.add_argument("--output-csv", type=Path, default=RELEASE / "examples" / "predictions.csv")
    parser.add_argument("--device", default=None, help="cuda or cpu")
    parser.add_argument("--skip-heartwise", action="store_true")
    parser.add_argument("--skip-efficientnet", action="store_true")
    parser.add_argument("--download", action="store_true", help="download missing weights")
    return parser.parse_args()


def load_signal(path: Path) -> np.ndarray:
    payload = path.read_text()
    arr = np.frombuffer(base64.b64decode(payload), dtype=np.float32).copy().reshape(-1, 12)
    if arr.shape != (2500, 12):
        raise ValueError(f"{path.name} has shape {arr.shape}; expected (2500, 12)")
    return arr


def ensure_jit(path: Path, download: bool) -> None:
    if path.is_file():
        return
    if not download:
        raise SystemExit(
            f"Missing EfficientNetV2 checkpoint: {path}\n"
            f"Download: huggingface-cli download {HF_JIT_REPO} afib_5y.pt --local-dir {path.parent}"
        )
    from huggingface_hub import hf_hub_download

    path.parent.mkdir(parents=True, exist_ok=True)
    hf_hub_download(repo_id=HF_JIT_REPO, filename="afib_5y.pt", local_dir=str(path.parent))


def ensure_heartwise(weights_dir: Path, download: bool) -> None:
    ready = (weights_dir / "best_model.h5").is_file() and (weights_dir / "config.json").is_file()
    if ready:
        return
    if not download:
        raise SystemExit(
            f"Missing ResNet-50 checkpoint under {weights_dir}\n"
            f"Download: huggingface-cli download {HF_RESNET_REPO} --local-dir {weights_dir}"
        )
    from huggingface_hub import snapshot_download

    weights_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=HF_RESNET_REPO, local_dir=str(weights_dir))


def torch_device(requested: str | None):
    import torch

    if requested is None:
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested != "cpu" and not torch.cuda.is_available():
        requested = "cpu"
    return torch.device(requested)


def predict_efficientnet(signals: list[np.ndarray], jit_path: Path, device) -> list[float]:
    import torch

    from ecg_signal_scale import scale_for_model_input
    from jit_afib_backend import jit_forward_logits, load_jit_afib_model

    model = load_jit_afib_model(str(jit_path), device)
    probs: list[float] = []
    for signal in signals:
        batch = torch.from_numpy(signal.T.copy()).unsqueeze(0).to(device)
        logit = jit_forward_logits(model, batch, signal_domain="mimic_uv")
        probs.append(float(torch.sigmoid(logit).detach().cpu().item()))
    return probs


def predict_heartwise(signals: list[np.ndarray], weights_dir: Path) -> list[float]:
    try:
        import tensorflow as tf
        import tensorflow_addons as tfa
        from tensorflow.keras.models import load_model
    except ImportError as exc:
        raise SystemExit(
            "ResNet-50 needs Python 3.9, tensorflow==2.13, and tensorflow-addons. "
            f"Import failed: {exc}"
        ) from exc
    if not tf.__version__.startswith("2.13"):
        raise SystemExit(f"best_model.h5 needs TensorFlow 2.13, found {tf.__version__}.")

    with (weights_dir / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    mean = float(config["MIMIC"]["mean"])
    std = float(config["MIMIC"]["std"])
    model = load_model(
        weights_dir / "best_model.h5",
        custom_objects={"Addons>F1Score": tfa.metrics.F1Score},
    )
    batch = np.stack([((signal - mean) / std).astype(np.float32) for signal in signals], axis=0)
    pred = model(batch, training=False).numpy().reshape(-1)
    return [float(value) for value in pred]


def previous_scores(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open(newline="") as handle:
        return {row["sample"]: row for row in csv.DictReader(handle)}


def main() -> None:
    args = parse_args()
    if args.skip_efficientnet and args.skip_heartwise:
        raise SystemExit("skip-efficientnet and skip-heartwise cannot both be set")
    paths = sorted(args.samples_dir.glob("*.base64"))
    if not paths:
        raise SystemExit(f"No .base64 files in {args.samples_dir}. Run prepare_mimic_samples.py")
    signals = [load_signal(path) for path in paths]
    prior = previous_scores(args.output_csv)

    efficientnet: list[str] | list[float]
    device_name = ""
    if args.skip_efficientnet:
        efficientnet = [prior.get(path.name, {}).get("efficientnetv2_af_risk", "") for path in paths]
    else:
        ensure_jit(args.jit_path, args.download)
        device = torch_device(args.device)
        device_name = str(device)
        efficientnet = predict_efficientnet(signals, args.jit_path, device)

    resnet: list[str] | list[float]
    resnet_note = ""
    if args.skip_heartwise:
        resnet = [prior.get(path.name, {}).get("resnet50_af_risk", "") for path in paths]
    else:
        try:
            ensure_heartwise(args.heartwise_dir, args.download)
            resnet = predict_heartwise(signals, args.heartwise_dir)
        except SystemExit as exc:
            resnet = [prior.get(path.name, {}).get("resnet50_af_risk", "") for path in paths]
            resnet_note = str(exc)
            print(resnet_note, file=sys.stderr)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample", "efficientnetv2_af_risk", "resnet50_af_risk"],
        )
        writer.writeheader()
        for path, p_eff, p_res in zip(paths, efficientnet, resnet):
            writer.writerow(
                {
                    "sample": path.name,
                    "efficientnetv2_af_risk": p_eff if isinstance(p_eff, str) else f"{p_eff:.6f}",
                    "resnet50_af_risk": p_res if isinstance(p_res, str) else f"{p_res:.6f}",
                }
            )
    if device_name:
        print(f"Device: {device_name}")
    print(f"Saved {len(paths)} predictions to {args.output_csv}")


if __name__ == "__main__":
    main()
