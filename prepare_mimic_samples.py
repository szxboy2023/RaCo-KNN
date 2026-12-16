#!/usr/bin/env python3
"""Copy 10 MIMIC base64 files from tta_test.csv: 5 negative, 5 positive."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

RELEASE = Path(__file__).resolve().parent
TEST_CSV = RELEASE / "data" / "cohorts" / "mimic_pop" / "tta_test.csv"
SIGNAL_DIR = RELEASE / "originbase64_mimic"
OUT_DIR = RELEASE / "examples" / "mimic_samples"
MANIFEST = RELEASE / "examples" / "sample_manifest.csv"
PER_CLASS = 5


def main() -> None:
    if not TEST_CSV.is_file():
        raise SystemExit(f"Missing label table: {TEST_CSV}")
    if not SIGNAL_DIR.is_dir():
        raise SystemExit(f"Missing signal directory: {SIGNAL_DIR}")

    chosen: dict[str, list[dict[str, str]]] = {"0": [], "1": []}
    with TEST_CSV.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "afib_5y" not in reader.fieldnames:
            raise SystemExit(f"{TEST_CSV} has no afib_5y column")
        name_col = "afib_ecg_file_name" if "afib_ecg_file_name" in reader.fieldnames else "file_name"
        for row in reader:
            label = str(row["afib_5y"]).strip()
            if label not in chosen or len(chosen[label]) >= PER_CLASS:
                if all(len(items) >= PER_CLASS for items in chosen.values()):
                    break
                continue
            source = SIGNAL_DIR / row[name_col]
            if not source.is_file():
                continue
            chosen[label].append({"source": str(source), "afib_5y": label, "source_name": row[name_col]})

    missing = [label for label, items in chosen.items() if len(items) < PER_CLASS]
    if missing:
        raise SystemExit(f"Could not find {PER_CLASS} files for label(s) {missing}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("sample_*.base64"):
        old.unlink()

    rows = []
    index = 1
    for label in ("0", "1"):
        for item in chosen[label]:
            dest_name = f"sample_{index:02d}.base64"
            shutil.copyfile(item["source"], OUT_DIR / dest_name)
            rows.append(
                {
                    "sample": dest_name,
                    "afib_5y": item["afib_5y"],
                    "source_name": item["source_name"],
                }
            )
            index += 1

    with MANIFEST.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample", "afib_5y", "source_name"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} traces to {OUT_DIR}")
    print(f"Manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
