#!/usr/bin/env python3
"""Build a local MIMIC-IV-ECG AF prediction cohort.

The upstream HeartWise scripts contain several hard-coded local paths. This
script keeps the same cohort semantics but exposes paths as CLI arguments. It
can also emit ``run_tta_pipeline``-compatible CSVs and ``.base64`` signals for
the current JMIR project.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
from scripts.tta_split_utils import mimic_three_way_patient_split


ECG_FEATURES = [
    "rr_interval",
    "p_onset",
    "p_end",
    "qrs_onset",
    "qrs_end",
    "t_end",
    "p_axis",
    "qrs_axis",
    "t_axis",
]

COMORBIDITIES_OF_INTEREST = {
    "atrial_fibrillation": {"name": "AFIB", "codes": ["42731", "I480", "I481", "I482"]},
    "atrial_flutter": {"name": "AFL", "codes": ["42732", "I483", "I484", "I489"]},
    "heart_failure": {"name": "HF", "codes": ["428", "I50"]},
    "coronary_artery_disease": {
        "name": "CAD",
        "codes": ["410", "411", "412", "413", "414", "I20", "I21", "I22", "I25"],
    },
    "chronic_obstructive_pulmonary_disease": {"name": "COPD", "codes": ["491", "492", "496", "J44"]},
    "hypertension": {"name": "HTN", "codes": ["401", "402", "403", "404", "405", "I10", "I11", "I12", "I13", "I15"]},
    "diabetes": {"name": "DB", "codes": ["250", "E10", "E11", "E12", "E13", "E14"]},
    "stroke": {"name": "STK", "codes": ["434", "435", "436", "I63", "I64"]},
    "dyslipidemia": {"name": "DLP", "codes": ["272", "E78"]},
    "obesity": {"name": "OBY", "codes": ["278", "E66"]},
    "chronic_kidney_disease": {"name": "CKD", "codes": ["585", "586", "N18", "N19"]},
    "sleep_apnea": {"name": "OSA", "codes": ["3272", "78057", "G473"]},
    "hyperthyroidism": {"name": "HYPERT4", "codes": ["242", "E05"]},
    "vascular_disease": {"name": "VASC", "codes": ["440", "433", "434", "I65", "I66", "I70"]},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create HeartWise-compatible MIMIC ECG npy files and label tables."
    )
    parser.add_argument(
        "--mimic-ecg-dir",
        type=Path,
        default=ROOT / "data" / "mimic-iv-ecg" / "1.0",
        help="Directory containing MIMIC-IV-ECG 1.0 files, record_list.csv, and machine_measurements.csv.",
    )
    parser.add_argument(
        "--mimic-hosp-dir",
        type=Path,
        default=None,
        help="Directory containing MIMIC-IV hosp tables, e.g. patients.csv.gz and admissions.csv.gz.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "heartwise_mimic",
        help="Output directory for npy files, manifests, and label tables.",
    )
    parser.add_argument(
        "--tta-input-dir",
        type=Path,
        default=ROOT / "inputs_mimic",
        help="Directory for run_tta_pipeline-compatible tta_test.csv and tta_train_unlabeled.csv.",
    )
    parser.add_argument(
        "--tta-signals-dir",
        type=Path,
        default=ROOT / "originbase64_mimic",
        help="Directory for run_tta_pipeline-compatible .base64 ECG signals.",
    )
    parser.add_argument(
        "--tta-test-frac",
        type=float,
        default=0.5,
        help="Patient-level fraction of non-calibration patients assigned to labeled tta_test.csv.",
    )
    parser.add_argument(
        "--tta-calibrate-patients",
        type=int,
        default=500,
        help="Number of patients reserved for labeled tta_calibrate.csv.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for patient-level TTA split.")
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit on ECG rows.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing npy files.")
    parser.add_argument("--skip-waveforms", action="store_true", help="Do not convert WFDB waveform files to npy.")
    parser.add_argument("--skip-manifest", action="store_true", help="Do not write HeartWise waveform manifest files.")
    parser.add_argument("--skip-labels", action="store_true", help="Do not build AF/AFL label tables.")
    parser.add_argument("--write-tta", action="store_true", help="Write JMIR run_tta_pipeline-compatible files.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect inputs and planned outputs without writing data.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def read_csv_auto(path: Path) -> pd.DataFrame:
    compression = "gzip" if path.suffix == ".gz" else None
    return pd.read_csv(path, compression=compression, low_memory=False)


def find_table(directory: Path | None, names: Iterable[str]) -> Path | None:
    if directory is None:
        return None
    for name in names:
        candidate = directory / name
        if candidate.exists():
            return candidate
    return None


def report_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col.startswith("report_")]


def check_strings(row: pd.Series, needle: str) -> int:
    needle = needle.lower()
    for value in row:
        if pd.notna(value) and needle in str(value).lower():
            return 1
    return 0


def load_ecg_inputs(mimic_ecg_dir: Path, limit: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    records_path = mimic_ecg_dir / "record_list.csv"
    measurements_path = mimic_ecg_dir / "machine_measurements.csv"
    if not records_path.exists():
        raise FileNotFoundError(records_path)
    if not measurements_path.exists():
        raise FileNotFoundError(measurements_path)

    records = read_csv_auto(records_path)
    if limit is not None:
        records = records.head(limit).copy()

    subject_ids = set(records["subject_id"].unique())
    chunks = []
    for chunk in pd.read_csv(measurements_path, chunksize=200_000, low_memory=False):
        chunk = chunk[chunk["subject_id"].isin(subject_ids)]
        if not chunk.empty:
            chunks.append(chunk)
    measurements = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    return records, measurements


def build_merged_ecg(records: pd.DataFrame, measurements: pd.DataFrame, npy_root: Path) -> pd.DataFrame:
    merged = pd.merge(records, measurements, on=["subject_id", "study_id"], how="inner", suffixes=("_x", "_y"))
    reports = report_columns(merged)
    merged["aggregated_report"] = merged[reports].apply(
        lambda row: "|".join(row.dropna().astype(str)), axis=1
    )
    merged["afib"] = merged[reports].apply(lambda row: check_strings(row, "atrial fibrillation"), axis=1)
    merged["afl"] = merged[reports].apply(lambda row: check_strings(row, "atrial flutter"), axis=1)
    merged["sinus"] = merged[reports].apply(lambda row: check_strings(row, "sinus"), axis=1)
    merged["npy_path"] = merged["path"].apply(lambda rel: str(npy_root / f"{rel}.npy"))
    return merged


def convert_waveforms(merged: pd.DataFrame, mimic_ecg_dir: Path, overwrite: bool) -> tuple[int, int]:
    import wfdb

    ok = 0
    failed = 0
    for row in tqdm(merged.itertuples(index=False), total=len(merged), desc="Converting WFDB to npy"):
        source = mimic_ecg_dir / row.path
        dest = Path(row.npy_path)
        if dest.exists() and not overwrite:
            ok += 1
            continue
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            record = wfdb.rdrecord(str(source))
            np.save(dest, record.p_signal * 1000)
            ok += 1
        except Exception as exc:  # noqa: BLE001
            failed += 1
            logging.warning("Failed to convert %s: %s", source, exc)
    return ok, failed


def reorder_mimic_to_jmir_leads(signal: np.ndarray) -> np.ndarray:
    """Convert MIMIC order I,II,III,aVR,aVF,aVL,V1... to JMIR XML order."""
    if signal.shape[1] != 12:
        raise ValueError(f"Expected 12 leads, got shape {signal.shape}")
    return signal[:, [0, 1, 2, 3, 5, 4, 6, 7, 8, 9, 10, 11]]


def downsample_to_2500(signal: np.ndarray) -> np.ndarray:
    if signal.shape[0] < 2500:
        raise ValueError(f"Signal too short: {signal.shape[0]}")
    if signal.shape[0] == 2500:
        return signal
    step = signal.shape[0] // 2500
    return signal[::step, :][:2500, :]


def save_base64_signal(signal: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = base64.b64encode(signal.astype(np.float32).tobytes()).decode("utf-8")
    path.write_text(payload)


def load_mimic_signal_for_jmir(source: Path) -> np.ndarray:
    import wfdb

    record = wfdb.rdrecord(str(source))
    signal = record.p_signal * 1000
    signal = reorder_mimic_to_jmir_leads(signal)
    return downsample_to_2500(signal)


def load_patients_for_manifest(patients_path: Path | None) -> pd.DataFrame | None:
    if patients_path is None or not patients_path.exists():
        return None
    patients = read_csv_auto(patients_path)
    return patients.set_index("subject_id", drop=False)


def write_manifest(merged: pd.DataFrame, patients: pd.DataFrame | None, output_dir: Path) -> None:
    rows = []
    for row in tqdm(merged.itertuples(index=False), total=len(merged), desc="Writing manifest"):
        gender = "missing"
        age_at_ecg = "missing"
        if patients is not None and row.subject_id in patients.index:
            patient = patients.loc[row.subject_id]
            ecg_time = pd.to_datetime(row.ecg_time_x)
            age_at_ecg = ecg_time.year - int(patient["anchor_year"]) + int(patient["anchor_age"])
            gender = patient["gender"]

        values = [gender, age_at_ecg, row.aggregated_report, row.npy_path]
        for feature in ECG_FEATURES:
            values.append(getattr(row, feature, ""))
        rows.append(values)

    columns = ["gender", "age_at_ecg", "reports", "waveform_path", *ECG_FEATURES]
    manifest = pd.DataFrame(rows, columns=columns)
    manifest.to_csv(output_dir / "mimic_waveform_manifest.csv", index=False)
    manifest[["waveform_path"]].to_csv(output_dir / "ecg_files_mimic.txt", index=False, header=False)


def prepare_diagnoses(hosp_dir: Path) -> pd.DataFrame:
    admissions_path = find_table(hosp_dir, ["admissions.csv.gz", "admissions.csv"])
    diagnoses_path = find_table(hosp_dir, ["diagnoses_icd.csv.gz", "diagnoses_icd.csv"])
    if admissions_path is None or diagnoses_path is None:
        raise FileNotFoundError("Need admissions.csv(.gz) and diagnoses_icd.csv(.gz) for label tables.")
    admissions = read_csv_auto(admissions_path)
    diagnoses = read_csv_auto(diagnoses_path)
    merged = pd.merge(admissions, diagnoses, on=["subject_id", "hadm_id"], how="inner")
    merged["icd_code"] = merged["icd_code"].astype(str)
    merged["admittime"] = pd.to_datetime(merged["admittime"])
    merged["dischtime"] = pd.to_datetime(merged["dischtime"])
    return merged


def process_patient_data(
    pid: int,
    patient_info: pd.Series,
    sub_ecg: pd.DataFrame,
    sub_diagnosis: pd.DataFrame,
) -> dict:
    patient_row: dict[str, object] = {
        "subject_id": pid,
        "sex": patient_info["gender"],
        "anchor_age": patient_info["anchor_age"],
        "anchor_year": patient_info["anchor_year"],
    }

    has_hosp = not sub_diagnosis.empty
    for comorbidity, data in COMORBIDITIES_OF_INTEREST.items():
        codes = tuple(data["codes"])
        name = data["name"]
        patient_row[name] = int(sub_diagnosis["icd_code"].str.startswith(codes).any()) if has_hosp else ""

    af_codes = tuple(
        COMORBIDITIES_OF_INTEREST["atrial_fibrillation"]["codes"]
        + COMORBIDITIES_OF_INTEREST["atrial_flutter"]["codes"]
    )
    af_diagnosis = sub_diagnosis[sub_diagnosis["icd_code"].str.startswith(af_codes)].copy()
    patient_row["t_af_hosp_earliest"] = af_diagnosis["admittime"].min() if not af_diagnosis.empty else ""

    sub_ecg = sub_ecg.copy()
    sub_ecg["afib_or_afl"] = ((sub_ecg["afib"] == 1) | (sub_ecg["afl"] == 1)).astype(int)
    sub_ecg_af = sub_ecg[sub_ecg["afib_or_afl"] == 1].copy()
    if not sub_ecg_af.empty:
        sub_ecg_af["ecg_time_x"] = pd.to_datetime(sub_ecg_af["ecg_time_x"])
        patient_row["t_af_ecg_earliest"] = sub_ecg_af["ecg_time_x"].min()
        patient_row["AFIB"] = 1 if sub_ecg_af["afib"].sum() > 0 else 0
        patient_row["AFL"] = 1 if sub_ecg_af["afl"].sum() > 0 else 0
    else:
        patient_row["t_af_ecg_earliest"] = ""
        patient_row["AFIB"] = 0
        patient_row["AFL"] = 0
    patient_row["AF"] = int(patient_row["AFIB"] == 1 or patient_row["AFL"] == 1)

    ecg_af_time = patient_row["t_af_ecg_earliest"]
    hosp_af_time = patient_row["t_af_hosp_earliest"]
    if isinstance(ecg_af_time, pd.Timestamp) and isinstance(hosp_af_time, pd.Timestamp):
        patient_row["t_af_earliest"] = min(ecg_af_time, hosp_af_time)
        patient_row["t_af_earliest_source"] = (
            "same" if ecg_af_time == hosp_af_time else "ecg" if ecg_af_time < hosp_af_time else "hosp"
        )
    elif isinstance(hosp_af_time, pd.Timestamp):
        patient_row["t_af_earliest"] = hosp_af_time
        patient_row["t_af_earliest_source"] = "hosp"
    elif isinstance(ecg_af_time, pd.Timestamp):
        patient_row["t_af_earliest"] = ecg_af_time
        patient_row["t_af_earliest_source"] = "ecg"
    else:
        patient_row["t_af_earliest"] = ""
        patient_row["t_af_earliest_source"] = ""

    patient_row["t_latest_ecg"] = pd.to_datetime(sub_ecg["ecg_time_x"]).max()
    if has_hosp:
        patient_row["t_latest_hosp"] = sub_diagnosis["dischtime"].max()
        patient_row["t_latest"] = max(patient_row["t_latest_hosp"], patient_row["t_latest_ecg"])
        patient_row["t_latest_source"] = (
            "hosp"
            if patient_row["t_latest_hosp"] > patient_row["t_latest_ecg"]
            else "ecg"
            if patient_row["t_latest_hosp"] < patient_row["t_latest_ecg"]
            else "same"
        )
    else:
        patient_row["t_latest"] = patient_row["t_latest_ecg"]
        patient_row["t_latest_source"] = "ecg"

    return {
        key: value.strftime("%Y-%m-%d %H:%M:%S") if isinstance(value, pd.Timestamp) else value
        for key, value in patient_row.items()
    }


def process_ecg_rows(sub_ecg: pd.DataFrame, patient_row: dict) -> pd.DataFrame:
    ecg_rows = sub_ecg[
        [
            "subject_id",
            "study_id",
            "ecg_time_x",
            "path",
            "npy_path",
            "afl",
            "afib",
            "sinus",
            "aggregated_report",
        ]
    ].copy()
    ecg_rows = ecg_rows.rename(columns={"path": "source_path", "npy_path": "path"})
    ecg_rows["ecg_time_x"] = pd.to_datetime(ecg_rows["ecg_time_x"])

    if patient_row["t_af_earliest"]:
        earliest = pd.to_datetime(patient_row["t_af_earliest"])
        ecg_rows["days_from_af"] = (ecg_rows["ecg_time_x"] - earliest).dt.days
        ecg_rows["is_within_5_years_of_af"] = (
            (ecg_rows["days_from_af"] >= -(5 * 365)) & (ecg_rows["days_from_af"] <= 0)
        ).astype(int)
    else:
        ecg_rows["days_from_af"] = pd.NA
        ecg_rows["is_within_5_years_of_af"] = pd.NA

    latest = pd.to_datetime(patient_row["t_latest"])
    ecg_rows["days_from_latest"] = (latest - ecg_rows["ecg_time_x"]).dt.days
    ecg_rows["sex"] = patient_row["sex"]
    ecg_rows["age_at_ecg"] = (
        ecg_rows["ecg_time_x"].dt.year - int(patient_row["anchor_year"]) + int(patient_row["anchor_age"])
    )
    return ecg_rows


def build_label_tables(merged: pd.DataFrame, patients_path: Path, hosp_dir: Path, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    patients = read_csv_auto(patients_path).set_index("subject_id", drop=False)
    diagnoses = prepare_diagnoses(hosp_dir)
    diagnoses_by_subject = dict(tuple(diagnoses.groupby("subject_id", sort=False)))

    final_ecg_rows = []
    patient_rows = []
    for pid, sub_ecg in tqdm(merged.groupby("subject_id", sort=False), desc="Building label tables"):
        if pid not in patients.index:
            logging.warning("Patient %s missing from patients table; skipping.", pid)
            continue
        sub_diagnosis = diagnoses_by_subject.get(pid, diagnoses.iloc[0:0])
        patient_row = process_patient_data(pid, patients.loc[pid], sub_ecg, sub_diagnosis)
        patient_rows.append(patient_row)
        final_ecg_rows.append(process_ecg_rows(sub_ecg, patient_row))

    table_dir = output_dir / "data-tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    final_ecg_df = pd.concat(final_ecg_rows, ignore_index=True) if final_ecg_rows else pd.DataFrame()
    patient_df = pd.DataFrame(patient_rows)
    final_ecg_df.to_csv(table_dir / "final_ecg_rows.csv", index=False)
    patient_df.to_csv(table_dir / "patient_rows.csv", index=False)
    return final_ecg_df, patient_df


def add_subgroup_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sex_group"] = out["gender"].apply(lambda value: value if value in ("M", "F") else "Unknown")
    ages = pd.to_numeric(out["age"], errors="coerce")

    def age_group(age: float) -> str:
        if pd.isna(age):
            return "年龄未知"
        if age < 65:
            return "<65岁"
        if age <= 75:
            return "65~75岁"
        return "≥75岁"

    out["age_group"] = ages.apply(age_group)
    return out


def heartwise_eligible_ecgs(final_ecg_df: pd.DataFrame) -> pd.DataFrame:
    df = final_ecg_df.copy()
    if df.empty:
        return df
    df["is_within_5_years_of_af"] = df["is_within_5_years_of_af"].fillna(0).astype(int)
    days_from_af = pd.to_numeric(df["days_from_af"], errors="coerce")
    age_at_ecg = pd.to_numeric(df["age_at_ecg"], errors="coerce")
    days_from_latest = pd.to_numeric(df["days_from_latest"], errors="coerce")
    keep = (
        (df["sinus"] == 1)
        & ((days_from_af < 0) | days_from_af.isna())
        & (age_at_ecg >= 18)
        & (days_from_latest > 0)
    )
    return df[keep].reset_index(drop=True)


def patient_level_split(subject_ids: pd.Series, test_frac: float, seed: int) -> set[int]:
    _, test_subjects, _ = mimic_three_way_patient_split(
        subject_ids,
        n_calibrate_patients=500,
        test_frac=test_frac,
        seed=seed,
    )
    return test_subjects


def tta_file_name(row: pd.Series) -> str:
    return f"mimic_{int(row['subject_id'])}_{int(row['study_id'])}.base64"


def write_tta_dataset(
    eligible_df: pd.DataFrame,
    mimic_ecg_dir: Path,
    tta_input_dir: Path,
    tta_signals_dir: Path,
    test_frac: float,
    seed: int,
    overwrite: bool,
    n_calibrate_patients: int = 500,
) -> None:
    if eligible_df.empty:
        raise RuntimeError("No HeartWise-eligible sinus ECGs available for TTA export.")

    tta_input_dir.mkdir(parents=True, exist_ok=True)
    tta_signals_dir.mkdir(parents=True, exist_ok=True)

    cal_subjects, test_subjects, adapt_subjects = mimic_three_way_patient_split(
        eligible_df["subject_id"],
        n_calibrate_patients=n_calibrate_patients,
        test_frac=test_frac,
        seed=seed,
    )
    rows = []
    conversion_report = []

    for row in tqdm(eligible_df.itertuples(index=False), total=len(eligible_df), desc="Writing TTA base64"):
        row_dict = row._asdict()
        file_name = tta_file_name(pd.Series(row_dict))
        signal_path = tta_signals_dir / file_name
        status = "existing"
        message = ""
        if overwrite or not signal_path.exists():
            try:
                source = mimic_ecg_dir / str(row_dict["source_path"])
                signal = load_mimic_signal_for_jmir(source)
                if not np.isfinite(signal).all():
                    raise ValueError("Signal contains non-finite values.")
                save_base64_signal(signal, signal_path)
                status = "written"
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                message = str(exc)

        conversion_report.append(
            {
                "file_name": file_name,
                "subject_id": row_dict["subject_id"],
                "study_id": row_dict["study_id"],
                "status": status,
                "message": message,
            }
        )
        if status == "failed":
            continue

        rows.append(
            {
                "afib_5y": int(row_dict["is_within_5_years_of_af"]),
                "afib_ecg_file_name": file_name,
                "file_name": file_name,
                "patient_name": str(row_dict["subject_id"]),
                "gender": row_dict["sex"],
                "age": row_dict["age_at_ecg"],
                "location": "MIMIC-IV-ECG",
                "subject_id": row_dict["subject_id"],
                "study_id": row_dict["study_id"],
                "ecg_time": row_dict["ecg_time_x"],
                "days_from_af": row_dict["days_from_af"],
                "days_from_latest": row_dict["days_from_latest"],
                "aggregated_report": row_dict["aggregated_report"],
                "cohort": (
                    "calibrate"
                    if int(row_dict["subject_id"]) in cal_subjects
                    else "test"
                    if int(row_dict["subject_id"]) in test_subjects
                    else "adapt_unlabeled"
                ),
            }
        )

    report_df = pd.DataFrame(conversion_report)
    report_df.to_csv(tta_input_dir / "mimic_tta_signal_conversion_report.csv", index=False, encoding="utf-8-sig")
    tta_df = add_subgroup_columns(pd.DataFrame(rows))
    if tta_df.empty:
        raise RuntimeError("All TTA signal conversions failed.")

    test_df = tta_df[tta_df["cohort"] == "test"].copy()
    calibrate_df = tta_df[tta_df["cohort"] == "calibrate"].copy()
    adapt_df = tta_df[tta_df["cohort"] == "adapt_unlabeled"].copy()
    if test_df.empty or calibrate_df.empty or adapt_df.empty:
        raise RuntimeError(
            f"TTA split failed: test rows={len(test_df)}, calibrate rows={len(calibrate_df)}, "
            f"adapt rows={len(adapt_df)}. Adjust --tta-calibrate-patients or --tta-test-frac."
        )

    test_columns = [
        "afib_5y",
        "afib_ecg_file_name",
        "patient_name",
        "gender",
        "age",
        "location",
        "subject_id",
        "study_id",
        "ecg_time",
        "days_from_af",
        "days_from_latest",
        "sex_group",
        "age_group",
        "aggregated_report",
    ]
    test_df[test_columns].to_csv(tta_input_dir / "tta_test.csv", index=False, encoding="utf-8")
    calibrate_df[test_columns].to_csv(tta_input_dir / "tta_calibrate.csv", index=False, encoding="utf-8")
    adapt_df[["file_name"]].to_csv(tta_input_dir / "tta_train_unlabeled.csv", index=False, encoding="utf-8")
    adapt_df.to_csv(tta_input_dir / "tta_adapt_meta.csv", index=False, encoding="utf-8-sig")
    tta_df.to_csv(tta_input_dir / "mimic_tta_manifest.csv", index=False, encoding="utf-8-sig")

    flow = pd.DataFrame(
        [
            {"step": "01_heartwise_eligible", "cohort": "all", "n_ecg": len(tta_df), "n_patients": tta_df["subject_id"].nunique()},
            {
                "step": "02_tta_calibrate",
                "cohort": "calibrate",
                "n_ecg": len(calibrate_df),
                "n_patients": calibrate_df["subject_id"].nunique(),
            },
            {"step": "03_tta_test", "cohort": "test", "n_ecg": len(test_df), "n_patients": test_df["subject_id"].nunique()},
            {
                "step": "04_tta_adapt_unlabeled",
                "cohort": "adapt_unlabeled",
                "n_ecg": len(adapt_df),
                "n_patients": adapt_df["subject_id"].nunique(),
            },
        ]
    )
    flow.to_csv(tta_input_dir / "tta_mimic_split_summary.csv", index=False, encoding="utf-8-sig")

    logging.info(
        "TTA export complete: calibrate=%s rows, test=%s rows, adapt=%s rows, signals=%s",
        len(calibrate_df),
        len(test_df),
        len(adapt_df),
        tta_signals_dir,
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s - %(levelname)s - %(message)s")

    mimic_ecg_dir = args.mimic_ecg_dir.resolve()
    output_dir = args.output_dir.resolve()
    npy_root = output_dir
    hosp_dir = args.mimic_hosp_dir.resolve() if args.mimic_hosp_dir else None
    patients_path = find_table(hosp_dir, ["patients.csv.gz", "patients.csv"])

    records, measurements = load_ecg_inputs(mimic_ecg_dir, args.limit)
    merged = build_merged_ecg(records, measurements, npy_root)

    logging.info("MIMIC ECG dir: %s", mimic_ecg_dir)
    logging.info("Output dir: %s", output_dir)
    logging.info("ECG rows selected: %s", len(records))
    logging.info("Rows after measurement merge: %s", len(merged))
    logging.info("Patients table: %s", patients_path or "not found")
    logging.info("Hosp dir: %s", hosp_dir or "not provided")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mimic_ecg_dir": str(mimic_ecg_dir),
                    "output_dir": str(output_dir),
                    "tta_input_dir": str(args.tta_input_dir.resolve()),
                    "tta_signals_dir": str(args.tta_signals_dir.resolve()),
                    "record_rows": int(len(records)),
                    "merged_rows": int(len(merged)),
                    "patients_path": str(patients_path) if patients_path else None,
                    "first_output_path": str(merged["npy_path"].iloc[0]) if not merged.empty else None,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_waveforms:
        converted, failed = convert_waveforms(merged, mimic_ecg_dir, args.overwrite)
        logging.info("Waveform conversion complete: converted_or_existing=%s failed=%s", converted, failed)

    if args.skip_manifest:
        logging.info("Skipping HeartWise waveform manifest.")
    else:
        manifest_patients = load_patients_for_manifest(patients_path)
        write_manifest(merged, manifest_patients, output_dir)

    final_ecg_df = pd.DataFrame()
    if args.skip_labels:
        logging.info("Skipping label table generation.")
    elif hosp_dir is None or patients_path is None:
        logging.warning("Skipping labels because --mimic-hosp-dir with patients/admissions/diagnoses was not provided.")
    else:
        final_ecg_df, _ = build_label_tables(merged, patients_path, hosp_dir, output_dir)

    if args.write_tta:
        if final_ecg_df.empty:
            table_path = output_dir / "data-tables" / "final_ecg_rows.csv"
            if table_path.exists():
                final_ecg_df = read_csv_auto(table_path)
            else:
                raise RuntimeError("--write-tta requires label tables. Provide --mimic-hosp-dir and do not use --skip-labels.")
        eligible = heartwise_eligible_ecgs(final_ecg_df)
        logging.info(
            "HeartWise-eligible sinus ECGs: %s rows, %s patients, positive_rate=%.4f",
            len(eligible),
            eligible["subject_id"].nunique() if not eligible.empty else 0,
            float(eligible["is_within_5_years_of_af"].mean()) if not eligible.empty else 0.0,
        )
        write_tta_dataset(
            eligible,
            mimic_ecg_dir,
            args.tta_input_dir.resolve(),
            args.tta_signals_dir.resolve(),
            args.tta_test_frac,
            args.seed,
            args.overwrite,
            n_calibrate_patients=args.tta_calibrate_patients,
        )

    logging.info("Done. ECG file list: %s", output_dir / "ecg_files_mimic.txt")


if __name__ == "__main__":
    main()
