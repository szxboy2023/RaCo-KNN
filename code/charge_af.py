"""CHARGE-AF linear predictor on the MIMIC test sets.

Coefficients are the Alonso 2013 simple model. Absolute risk is not required
for AUROC. Current smoking is omitted because it is not in the structured
hospital tables used here. A constant smoking term would not change ranking.
Measurements and diagnoses are those known at or before the ECG.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from paths import default_paths  # noqa: E402

HOSP = default_paths()["mimic_hosp_dir"]
OUT = ROOT / "result"
COHORTS = {
    "mimic_pop": default_paths()["mimic_pop"],
    "mimic_prec": default_paths()["mimic_prec"],
}
DRUG_PATTERN = (
    r"pril|sartan|olol|dipine|diltiazem|verapamil|hydralazine|clonidine|"
    r"hydrochlorothiazide|chlorthalidone|chlorothiazide|spironolactone|eplerenone|"
    r"doxazosin|prazosin|terazosin|minoxidil|methyldopa|aliskiren"
)
DRUG_EXCLUDE = r"prilocaine|ophth|ophthalmic| eye"
ICD = {
    "hf": ("428", "I50"),
    "dm": ("250", "E10", "E11", "E12", "E13", "E14"),
    "mi": ("410", "412", "I21", "I22", "I252"),
}
BETA = {
    "age_per_5": 0.508,
    "white": 0.465,
    "height_per_10cm": 0.248,
    "weight_per_15kg": 0.115,
    "sbp_per_20": 0.197,
    "dbp_per_10": -0.101,
    "antihypertensive": 0.349,
    "diabetes": 0.237,
    "heart_failure": 0.701,
    "myocardial_infarction": 0.496,
}


def read_split(folder: Path, cohort: str, split: str) -> pd.DataFrame:
    name = "tta_test.csv" if split == "test" else "tta_calibrate.csv"
    frame = pd.read_csv(folder / name)
    frame["cohort"] = cohort
    frame["split"] = split
    frame["ecg_time"] = pd.to_datetime(frame["ecg_time"])
    frame["ecg_date"] = frame["ecg_time"].dt.normalize()
    if "file_name" not in frame.columns and "afib_ecg_file_name" in frame.columns:
        frame["file_name"] = frame["afib_ecg_file_name"]
    if "gender" not in frame.columns and "sex" in frame.columns:
        frame["gender"] = frame["sex"]
    frame["gender"] = frame["gender"].astype(str).str.upper().str[0]
    return frame


def load_ecgs() -> pd.DataFrame:
    frames = []
    for cohort, folder in COHORTS.items():
        for split in ("test", "calibrate"):
            frames.append(read_split(folder, cohort, split))
    ecg = pd.concat(frames, ignore_index=True)
    ecg["row_id"] = np.arange(len(ecg))
    return ecg


def asof_last(ecg: pd.DataFrame, meas: pd.DataFrame, time_col: str, value_cols: list[str], ecg_time_col: str) -> pd.DataFrame:
    """Latest measurement at or before each ECG, within subject. Same timestamp counts as known."""
    left = ecg[["row_id", "subject_id", ecg_time_col]].copy()
    left["_ord"] = np.int8(1)
    right = meas[["subject_id", time_col, *value_cols]].copy()
    right = right.rename(columns={time_col: ecg_time_col})
    right["_ord"] = np.int8(0)
    both = pd.concat([left, right], ignore_index=True, sort=False)
    both = both.sort_values(["subject_id", ecg_time_col, "_ord"], kind="mergesort")
    both[value_cols] = both.groupby("subject_id", sort=False)[value_cols].ffill()
    kept = both.loc[both["_ord"].eq(1), ["row_id", *value_cols]]
    return kept.set_index("row_id")[value_cols]


def parse_number(value: str):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return np.nan


def parse_bp(value: str):
    text = str(value)
    if "/" not in text:
        return np.nan, np.nan
    left, right = text.split("/", 1)
    return parse_number(left), parse_number(right.split()[0])


def height_cm(value: str, name: str):
    number = parse_number(value)
    if not np.isfinite(number):
        return np.nan
    if "inch" in name.lower() or number < 100:
        number *= 2.54
    if 120 <= number <= 220:
        return number
    return np.nan


def weight_kg(value: str, name: str):
    number = parse_number(value)
    if not np.isfinite(number):
        return np.nan
    if "lb" in name.lower() or number > 250:
        number *= 0.45359237
    if 35 <= number <= 250:
        return number
    return np.nan


def load_omr(subjects: set[int]) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(HOSP / "omr.csv.gz", chunksize=1_000_000):
        chunk = chunk.loc[chunk["subject_id"].isin(subjects)]
        if len(chunk):
            parts.append(chunk)
    omr = pd.concat(parts, ignore_index=True)
    omr["chartdate"] = pd.to_datetime(omr["chartdate"])
    name = omr["result_name"].str.lower()
    keep = name.str.contains("blood pressure|height|weight") & ~name.str.contains("bmi")
    return omr.loc[keep].copy()


def load_diagnoses(subjects: set[int], admissions: pd.DataFrame) -> pd.DataFrame:
    dx = pd.read_csv(HOSP / "diagnoses_icd.csv.gz")
    dx = dx.loc[dx["subject_id"].isin(subjects), ["subject_id", "hadm_id", "icd_code", "icd_version"]]
    dx["icd_code"] = dx["icd_code"].astype(str).str.replace(".", "", regex=False).str.upper()
    dx = dx.merge(admissions[["hadm_id", "admittime"]], on="hadm_id", how="inner")
    for key, prefixes in ICD.items():
        dx[key] = dx["icd_code"].str.startswith(prefixes)
    return dx


def load_antihypertensive(subjects: set[int]) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(
        HOSP / "prescriptions.csv.gz",
        usecols=["subject_id", "starttime", "stoptime", "drug"],
        chunksize=1_000_000,
    ):
        chunk = chunk.loc[chunk["subject_id"].isin(subjects)]
        if chunk.empty:
            continue
        drug = chunk["drug"].fillna("").str.lower()
        mask = drug.str.contains(DRUG_PATTERN, regex=True) & ~drug.str.contains(DRUG_EXCLUDE, regex=True)
        if mask.any():
            parts.append(chunk.loc[mask, ["subject_id", "starttime", "stoptime"]])
    rx = pd.concat(parts, ignore_index=True)
    rx["starttime"] = pd.to_datetime(rx["starttime"], errors="coerce")
    rx["stoptime"] = pd.to_datetime(rx["stoptime"], errors="coerce")
    rx = rx.dropna(subset=["starttime"])
    open_ended = rx["stoptime"].isna()
    rx.loc[open_ended, "stoptime"] = rx.loc[open_ended, "starttime"] + pd.Timedelta(days=30)
    return rx.loc[rx["stoptime"].ge(rx["starttime"])].copy()


def active_medication(ecg: pd.DataFrame, rx: pd.DataFrame) -> np.ndarray:
    flag = np.zeros(len(ecg), dtype=bool)
    ecg_by_id = {sid: part for sid, part in ecg.groupby("subject_id")}
    rx_by_id = {sid: part for sid, part in rx.groupby("subject_id")}
    for sid, part in ecg_by_id.items():
        orders = rx_by_id.get(sid)
        if orders is None:
            continue
        starts = orders["starttime"].to_numpy()
        stops = orders["stoptime"].to_numpy()
        times = part["ecg_time"].to_numpy()
        hit = ((starts[None, :] <= times[:, None]) & (stops[None, :] >= times[:, None])).any(axis=1)
        flag[part["row_id"].to_numpy()] = hit
    return flag


def first_onset(dx: pd.DataFrame, column: str) -> pd.DataFrame:
    found = dx.loc[dx[column], ["subject_id", "admittime"]]
    return found.groupby("subject_id", as_index=False)["admittime"].min().rename(columns={"admittime": column + "_onset"})


def auc(y, score):
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    ok = np.isfinite(score)
    if ok.sum() < 20 or len(np.unique(y[ok])) < 2:
        return None, int(ok.sum())
    return float(roc_auc_score(y[ok], score[ok])), int(ok.sum())


def cluster_ci(y, score, patients, n_boot=1000):
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    patients = np.asarray(patients)
    ok = np.isfinite(score)
    y, score, patients = y[ok], score[ok], patients[ok]
    codes, _ = pd.factorize(patients, sort=False)
    groups = [np.flatnonzero(codes == i) for i in range(codes.max() + 1)]
    rng = np.random.default_rng(0)
    vals = []
    n_g = len(groups)
    for _ in range(n_boot):
        idx = np.concatenate([groups[j] for j in rng.integers(0, n_g, n_g)])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], score[idx]))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"lo": float(lo), "hi": float(hi), "n_boot": int(len(vals))}


def fit_auc(train_y, train_x, test_y, test_x):
    model = LogisticRegression(C=1e12, solver="lbfgs", max_iter=400)
    model.fit(train_x, train_y)
    pred = model.predict_proba(test_x)[:, 1]
    value, n = auc(test_y, pred)
    return value, n


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ecg = load_ecgs()
    subjects = set(ecg["subject_id"].astype(int))
    print(f"ecg {len(ecg)} subjects {len(subjects)}", flush=True)

    admissions = pd.read_csv(
        HOSP / "admissions.csv.gz",
        usecols=["subject_id", "hadm_id", "admittime", "race"],
    )
    admissions = admissions.loc[admissions["subject_id"].isin(subjects)].copy()
    admissions["admittime"] = pd.to_datetime(admissions["admittime"])
    print(f"admissions {len(admissions)}", flush=True)

    omr = load_omr(subjects)
    print(f"omr {len(omr)} {omr.result_name.value_counts().to_dict()}", flush=True)
    name = omr["result_name"].str.lower()
    bp = omr.loc[name.str.contains("blood pressure"), ["subject_id", "chartdate", "result_value"]].copy()
    parsed = bp["result_value"].map(parse_bp)
    bp["sbp"] = [pair[0] for pair in parsed]
    bp["dbp"] = [pair[1] for pair in parsed]
    bp = bp.dropna(subset=["sbp", "dbp"])
    bp = bp.loc[bp["sbp"].between(70, 250) & bp["dbp"].between(40, 150)]
    height = omr.loc[name.str.contains("height"), ["subject_id", "chartdate", "result_name", "result_value"]].copy()
    height["height_cm"] = [height_cm(v, n) for v, n in zip(height["result_value"], height["result_name"])]
    height = height.dropna(subset=["height_cm"])
    weight = omr.loc[name.str.contains("weight"), ["subject_id", "chartdate", "result_name", "result_value"]].copy()
    weight["weight_kg"] = [weight_kg(v, n) for v, n in zip(weight["result_value"], weight["result_name"])]
    weight = weight.dropna(subset=["weight_kg"])

    dx = load_diagnoses(subjects, admissions)
    print(f"diagnoses {len(dx)}", flush=True)
    rx = load_antihypertensive(subjects)
    print(f"antihypertensive orders {len(rx)}", flush=True)

    out = ecg.copy()
    out["race"] = asof_last(out, admissions, "admittime", ["race"], "ecg_time")["race"]
    known_race = out["race"].notna()
    out["white"] = np.where(known_race, out["race"].fillna("").str.upper().str.startswith("WHITE").astype(float), np.nan)
    out["height_cm"] = asof_last(out, height, "chartdate", ["height_cm"], "ecg_date")["height_cm"]
    out["weight_kg"] = asof_last(out, weight, "chartdate", ["weight_kg"], "ecg_date")["weight_kg"]
    pressure = asof_last(out, bp, "chartdate", ["sbp", "dbp"], "ecg_date")
    out["sbp"] = pressure["sbp"]
    out["dbp"] = pressure["dbp"]
    for column in ("hf", "dm", "mi"):
        onset = first_onset(dx, column)
        out = out.merge(onset, on="subject_id", how="left")
        out[column] = (out[column + "_onset"].notna() & (out[column + "_onset"] <= out["ecg_time"])).astype(float)
    print("marking active medicines", flush=True)
    out["antihypertensive"] = active_medication(out, rx)[out["row_id"].to_numpy()].astype(float)
    out["charge_without_smoking"] = (
        out["age"] / 5.0 * BETA["age_per_5"]
        + out["white"] * BETA["white"]
        + out["height_cm"] / 10.0 * BETA["height_per_10cm"]
        + out["weight_kg"] / 15.0 * BETA["weight_per_15kg"]
        + out["sbp"] / 20.0 * BETA["sbp_per_20"]
        + out["dbp"] / 10.0 * BETA["dbp_per_10"]
        + out["antihypertensive"] * BETA["antihypertensive"]
        + out["dm"] * BETA["diabetes"]
        + out["hf"] * BETA["heart_failure"]
        + out["mi"] * BETA["myocardial_infarction"]
    )
    components = ["white", "height_cm", "weight_kg", "sbp", "dbp", "antihypertensive", "dm", "hf", "mi"]
    out["complete"] = np.isfinite(out["charge_without_smoking"])
    summary = {
        "smoking": "omitted; smoking is not in the structured tables read here",
        "coefficients": BETA,
        "medication_definition": "generic antihypertensive stems, excluding loop diuretics and ophthalmic drops; order overlaps the ECG time",
        "time_rule": "latest OMR and race at or before the ECG; diagnoses from admissions at or before the ECG",
    }
    for cohort, folder in COHORTS.items():
        part = out.loc[out["cohort"].eq(cohort)]
        test = part.loc[part["split"].eq("test")]
        cal = part.loc[part["split"].eq("calibrate")]
        block = {
            "n_test": int(len(test)),
            "n_complete": int(test["complete"].sum()),
            "missing_fraction": {col: float(test[col].isna().mean()) for col in ("white", "height_cm", "weight_kg", "sbp", "dbp")},
            "prevalence_complete": float(test.loc[test["complete"], "afib_5y"].mean()) if test["complete"].any() else None,
        }
        value, n = auc(test["afib_5y"], test["charge_without_smoking"])
        block["charge_auroc"] = value
        block["charge_auroc_n"] = n
        if n and n > 50:
            block["charge_auroc_ci"] = cluster_ci(
                test["afib_5y"], test["charge_without_smoking"], test["subject_id"]
            )
        # Age and sex fitted on the calibration split, same rows with finite age and sex.
        cal_ok = cal["age"].notna() & cal["gender"].isin(["M", "F"])
        test_ok = test["age"].notna() & test["gender"].isin(["M", "F"])
        if cal_ok.sum() > 30 and test_ok.sum() > 30:
            xcal = np.column_stack([cal.loc[cal_ok, "age"], cal.loc[cal_ok, "gender"].eq("F").astype(float)])
            xtest = np.column_stack([test.loc[test_ok, "age"], test.loc[test_ok, "gender"].eq("F").astype(float)])
            block["age_sex_auroc"], block["age_sex_n"] = fit_auc(
                cal.loc[cal_ok, "afib_5y"].to_numpy(int), xcal,
                test.loc[test_ok, "afib_5y"].to_numpy(int), xtest,
            )
        both = test["complete"] & test_ok
        cal_both = cal["complete"] & cal_ok
        if cal_both.sum() > 30 and both.sum() > 30 and cal.loc[cal_both, "afib_5y"].nunique() > 1:
            xcal = np.column_stack(
                [
                    cal.loc[cal_both, "age"],
                    cal.loc[cal_both, "gender"].eq("F").astype(float),
                    cal.loc[cal_both, "charge_without_smoking"],
                ]
            )
            xtest = np.column_stack(
                [
                    test.loc[both, "age"],
                    test.loc[both, "gender"].eq("F").astype(float),
                    test.loc[both, "charge_without_smoking"],
                ]
            )
            block["age_sex_charge_auroc"], block["age_sex_charge_n"] = fit_auc(
                cal.loc[cal_both, "afib_5y"].to_numpy(int), xcal,
                test.loc[both, "afib_5y"].to_numpy(int), xtest,
            )
        for model, pred_name in (("ResNet-50", "heartwise_test_pred.csv"), ("EfficientNetV2", "jit_test_pred.csv")):
            pred = pd.read_csv(folder / pred_name)
            merged = test.merge(pred, left_on="file_name", right_on="file_name", how="left")
            block[model] = {}
            block[model]["auroc"], block[model]["n"] = auc(merged["afib_5y"], merged["pred"])
            block[model]["auroc_on_charge_complete"], block[model]["n_complete"] = auc(
                merged.loc[merged["complete"], "afib_5y"], merged.loc[merged["complete"], "pred"]
            )
        summary[cohort] = block
        print(cohort, {k: block[k] for k in block if k in ("n_test", "n_complete", "charge_auroc", "age_sex_auroc")}, flush=True)

    keep = [
        "cohort", "split", "subject_id", "study_id", "file_name", "ecg_time", "afib_5y", "age", "gender",
        "race", "white", "height_cm", "weight_kg", "sbp", "dbp", "antihypertensive", "dm", "hf", "mi",
        "charge_without_smoking", "complete",
    ]
    out[keep].to_csv(OUT / "charge_components.csv", index=False)
    (OUT / "charge_af_summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", OUT / "charge_af_summary.json", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CHARGE-AF, age and sex, on the MIMIC cohort directories.")
    parser.add_argument("--hosp-dir", type=Path, default=HOSP)
    parser.add_argument("--pop-dir", type=Path, default=COHORTS["mimic_pop"])
    parser.add_argument("--prec-dir", type=Path, default=COHORTS["mimic_prec"])
    parser.add_argument("--out-dir", type=Path, default=OUT)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    HOSP = args.hosp_dir
    OUT = args.out_dir
    COHORTS = {"mimic_pop": args.pop_dir, "mimic_prec": args.prec_dir}
    main()
