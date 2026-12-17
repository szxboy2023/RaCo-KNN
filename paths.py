"""Default data locations, relative to the repository root."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    here = Path(__file__).resolve().parent
    if (here / "build_cohorts.py").is_file() and (here / "paths.py").is_file():
        return here
    raise RuntimeError("repository root not found")


def default_paths() -> dict[str, Path]:
    root = repo_root()
    data = root / "data"
    return {
        "repo": root,
        "mimic_ecg_dir": data / "mimic-iv-ecg" / "1.0",
        "mimic_hosp_dir": data / "mimic-iv" / "hosp",
        "heartwise_dir": data / "heartwise_mimic",
        "signals_dir": root / "originbase64_mimic",
        "split_csv": data / "mimic_split_generated_placeholder.csv",
        "final_ecg_rows": data / "heartwise_mimic" / "data-tables" / "final_ecg_rows.csv",
        "mimic_pop": data / "cohorts" / "mimic_pop",
        "mimic_prec": data / "cohorts" / "mimic_prec",
    }
