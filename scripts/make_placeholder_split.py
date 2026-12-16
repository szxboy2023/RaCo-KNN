#!/usr/bin/env python3
"""Write a pseudo study split whose ids match a MIMIC-IV-ECG record list.

subject_id and study_id are copied from record_list.csv. Each patient is
assigned train or test once, and every study of that patient receives that
label. The draw uses seed 0 and equal probability. passed_qc is 1.

This file can drive build_cohorts.py. It is not the DeepECG author split.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a pseudo MIMIC study split from record_list.csv.")
    parser.add_argument("--record-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-prob", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.train_prob < 1:
        raise SystemExit("--train-prob must be between 0 and 1")
    subjects: set[int] = set()
    rows: list[tuple[int, int]] = []
    with args.record_list.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"subject_id", "study_id"} <= set(reader.fieldnames):
            raise SystemExit(f"{args.record_list} needs subject_id and study_id")
        for record in reader:
            subject_id = int(record["subject_id"])
            study_id = int(record["study_id"])
            subjects.add(subject_id)
            rows.append((subject_id, study_id))
    rng = random.Random(args.seed)
    train_subjects = {subject_id for subject_id in subjects if rng.random() < args.train_prob}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    n_train = 0
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["subject_id", "study_id", "split", "passed_qc"])
        writer.writeheader()
        for subject_id, study_id in rows:
            split = "train" if subject_id in train_subjects else "test"
            n_train += split == "train"
            writer.writerow(
                {
                    "subject_id": subject_id,
                    "study_id": study_id,
                    "split": split,
                    "passed_qc": 1,
                }
            )
    print(
        f"wrote {args.output} studies={len(rows)} patients={len(subjects)} "
        f"train_studies={n_train} test_studies={len(rows) - n_train}"
    )


if __name__ == "__main__":
    main()
