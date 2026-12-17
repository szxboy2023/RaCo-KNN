# RaCo-KNN

This note is the path from a PhysioNet MIMIC download to the MIMIC-Pop and MIMIC-Prec numbers. MH-MUSE is a local cohort and is not on PhysioNet. Commands are run from the repository root.

Headline test-set AUROC, patient-cluster bootstrap, 1,000 draws, seed 0:

| Cohort | Model | Baseline | RaCo-KNN |
| --- | --- | ---: | ---: |
| MIMIC-Pop | ResNet-50 | 0.700 | 0.709 |
| MIMIC-Pop | EfficientNetV2 | 0.664 | 0.688 |
| MIMIC-Prec | ResNet-50 | 0.719 | 0.737 |
| MIMIC-Prec | EfficientNetV2 | 0.677 | 0.708 |

A new build matches these values when it uses the same DeepECG study split, the same patient roles, and the saved specialist scores. A fresh patient split changes the test set, so the AUROC will move.

## Method

Figure 1 is the submitted cohort diagram and the RaCo-KNN workflow. It is stored at `figure/Figure_1.png`. The figure script does not redraw it.

![Figure 1. Patient-level partitions in the three evaluation scenarios, and RaCo-KNN inference with separate calibration.](figure/Figure_1.png)

Panel A counts ECGs, with patients in parentheses. MIMIC-Pop keeps every eligible ECG and does not require follow-up after the tracing. MIMIC-Prec keeps an ECG when atrial fibrillation occurs within 5 years or the record stays free of atrial fibrillation for at least 5 years. Patient roles are assigned before the DeepECG pretraining split is applied, and patients are not reassigned after that exclusion. MH-MUSE starts from 7,352 ECGs in 4,477 patients and excludes 2,103, leaving 5,249 ECGs in 4,101 patients. Panel B is the frozen-weight fusion: the neighborhood mean of 21 repository probabilities, the Mahalanobis reliability of the query embedding, and the confidence of the specialist probability. Platt scaling and the decision threshold are fit on the calibration set and then applied unchanged.

## Environment

Two environments. They do not share a Python version.

Figures, tables, EfficientNetV2, and the SSL encoder use Python 3.12.3:

```bash
pip install -r requirements-analysis.txt
```

That file pins numpy 2.3.2, pandas 3.0.3, scikit-learn 1.8.0, scipy 1.17.1, matplotlib 3.10.5, torch 2.8.0, and tqdm 4.66.2. `huggingface_hub` in the same file is only the checkpoint download client.

ResNet-50 is a TensorFlow 2.13.1 checkpoint and does not load on Python 3.12. Use Python 3.9:

```bash
pip install -r requirements-resnet50.txt
```

Call that interpreter below as `python3.9`.

## Configuration

`configs/racoknn.yaml` holds the settings used for the reported analyses: neighbor count, fusion scales, the P99 reliability map, covariance shrinkage, patient-cluster bootstrap count and seeds, and the cohort age, outcome window, and patient-role draw. `build_cohorts.py`, `code/run_holdout_racoknn.py`, `code/compute_complete_tables.py`, and `code/figures/make_figures.py` read that file. Result tables written as JSON stay out of git; this YAML file does not.

## Data

Credentialed PhysioNet downloads:

- MIMIC-IV-ECG 1.0: https://physionet.org/content/mimic-iv-ecg/1.0/
- MIMIC-IV 2.2 hospital tables: https://physionet.org/content/mimiciv/2.2/

Put them under `data/` in this repository. `paths.py` function `default_paths` is the default:

| Content | Path |
| --- | --- |
| ECG waveforms, `record_list.csv`, `machine_measurements.csv` | `data/mimic-iv-ecg/1.0` |
| `patients.csv.gz`, `admissions.csv.gz`, `diagnoses_icd.csv.gz` | `data/mimic-iv/hosp` |
| Label table written by the build script | `data/heartwise_mimic/data-tables/final_ecg_rows.csv` |
| 2500 x 12 base64 signals | `originbase64_mimic/` |
| Generated placeholder study split | `data/mimic_split_generated_placeholder.csv` |

`data/mimic_split_generated_placeholder.csv` is a generated stand-in, not the DeepECG author split. It has columns `subject_id`, `study_id`, `split`, and `passed_qc`. After the MIMIC-IV-ECG record list is on disk, rebuild it so the ids match those studies:

```bash
python scripts/make_placeholder_split.py \
  --record-list data/mimic-iv-ecg/1.0/record_list.csv \
  --output data/mimic_split_generated_placeholder.csv
```

`subject_id` and `study_id` are copied from `record_list.csv`. Each patient is assigned `train` or `test` with seed 0 and equal probability, and every study of that patient gets the same label. `passed_qc` is 1. This is not the DeepECG author split. Studies labeled `train` stay out of the adaptation repository, the calibration set, and the test set. To reproduce the paper, request the author split and replace this file.

Published partitions, after the build below:

| Cohort | Test / calibration / repository tables |
| --- | --- |
| MIMIC-Pop | `data/cohorts/mimic_pop/` |
| MIMIC-Prec | `data/cohorts/mimic_prec/` |

`*.csv`, `*.npz`, and `*.pt` are gitignored, so a fresh clone does not contain waveforms, weights, or the result tables.

## Weights

Both prediction checkpoints are public. They are not committed.

ResNet-50, HeartWise ECG-AI-AF-MHI:

https://huggingface.co/heartwise/ecgAI_AF_MHI

```bash
huggingface-cli download heartwise/ecgAI_AF_MHI \
  --local-dir weights/heartwise_ecgAI_AF_MHI
```

Files used: `best_model.h5`, `config.json`. MIMIC waveforms use the `MIMIC` block in `config.json` (mean 7.1039143, std 196.01025).

EfficientNetV2, DeepECG `efficientnetv2_afib_5y`:

https://huggingface.co/heartwise/EfficientNetV2_AFIB_5y

```bash
huggingface-cli download heartwise/EfficientNetV2_AFIB_5y afib_5y.pt \
  --local-dir weights/efficientnetv2_afib_5y
```

Load with `torch.jit.load`. MIMIC microvolt signals are divided by 1000 and then multiplied by `1/0.0048` before the forward pass.

Neighbor search uses the DeepECG-SSL encoder, 768 dimensions after averaging over time. The encoder code is not part of RaCo-KNN. `fairseq_signals/` is the signal fork of Facebook fairseq, published separately as [fairseq-signals](https://github.com/Jwoo5/fairseq-signals) (MIT). DeepECG-SSL loads its checkpoint through that package. Baseline AUROC can be computed without it. RaCo-KNN cannot.

`code/extract_ssl.py` imports `fairseq_signals/utils/checkpoint_utils.py` from the repository root, so the package directory itself must be named `fairseq_signals/` there:

```bash
git clone https://github.com/Jwoo5/fairseq-signals.git
cp -a fairseq-signals/fairseq_signals fairseq_signals
pip install -e fairseq-signals
```

The checkpoint is a separate file, `SSL_pretrained.pt`, from the HeartWise release used in the paper (`heartwise/SSL_Pretrained_model`, commit 056b314, 27 January 2025):

```bash
huggingface-cli download heartwise/SSL_Pretrained_model SSL_pretrained.pt \
  --local-dir weights/SSL_Pretrained_model
```

## Usage

### 1. Labels and waveforms

```bash
python scripts/build_heartwise_mimic_testset.py \
  --mimic-ecg-dir data/mimic-iv-ecg/1.0 \
  --mimic-hosp-dir data/mimic-iv/hosp \
  --output-dir data/heartwise_mimic \
  --tta-signals-dir originbase64_mimic \
  --write-tta
```

This writes `final_ecg_rows.csv`. `--write-tta` is required for the `.base64` files; without it the script stops at the label table and npy conversion. It does not assign patients to test, calibration, or the repository. One `.base64` file is written for each ECG that meets the MIMIC-Pop acquisition rule: sinus rhythm, age at least 18, and `days_from_af` missing or negative. The last available ECG is included, and no minimum follow-up is required. MIMIC-Prec applies its five-year rule later in `build_cohorts.py`. Lead order is I, II, III, aVR, aVL, aVF, V1–V6, 2500 samples.

### 2. Cohorts

```bash
python build_cohorts.py
```

This reads `data/heartwise_mimic/data-tables/final_ecg_rows.csv` and `data/mimic_split_generated_placeholder.csv`, then writes `data/cohorts/mimic_pop/` and `data/cohorts/mimic_prec/`. Each directory gets `tta_test.csv`, `tta_calibrate.csv`, and `tta_train_unlabeled.csv`.

Patient roles are assigned once on each cohort's eligible patients, before the DeepECG file is applied. Unique patient ids are sorted, shuffled with seed 0, and the first 500 become calibration. Half of the remaining patients become test and half become the repository. Pop and Prec draw separately. The split file does not draw patients again. Train studies are removed and each ECG keeps its patient role. Pop test and calibration then keep only test-split studies; a test or calibration patient's other studies are dropped rather than moved into the repository. The Pop repository keeps the remaining patients' non-train studies, including studies absent from the split file. Prec test, calibration, and repository keep only test-split studies, so the calibration count can fall below 500. To reproduce the paper, replace the pseudo split with the file from the DeepECG authors. The published 90,475 and 22,708 also depend on the label table and waveforms used for that run.

MIMIC-Pop keeps a sinus ECG from an adult when `days_from_af` is missing or negative. A negative `days_from_af` means the first AF record is after the ECG. The label `afib_5y` is 1 when that record falls within 1,825 days.

MIMIC-Prec keeps the same positive rule, and keeps a negative ECG only when `days_from_af` is missing and `days_from_latest` is at least 1,825.

### Private records

One label table is enough. Use the same columns as `final_ecg_rows.csv`:

| Column | Meaning |
| --- | --- |
| `subject_id` | Patient id |
| `study_id` | ECG id, joined to the split file |
| `file_name` | File name in the signal directory |
| `age` | Age in years |
| `sex` | `M`, `F`, or `Unknown` |
| `sinus` | 1 if the ECG is sinus; omit the column if every row is sinus |
| `days_from_af` | Negative if the first AF is after the ECG; blank if no AF |
| `days_from_latest` | Days from this ECG to the last follow-up |

Store one ECG per file in `originbase64_mimic/`, or pass another directory. Each file is base64 text of a float32 array with shape `(2500, 12)`, lead order I, II, III, aVR, aVL, aVF, V1–V6. `file_name` must match the file. A private cohort can omit the split file's real ids; unlisted studies are not treated as train. To keep a study out of test and calibration, put it in the split with `split=train`.

### 3. Before and after adaptation

Write baseline probabilities in cohort order to `heartwise_test_pred.csv` or `jit_test_pred.csv`, with a `pred` column. After neighbor fusion, write `heartwise_raco_test_pred.csv` the same way.

```bash
python cohort_metrics.py --cohort-dir data/cohorts/mimic_pop
python cohort_metrics.py --cohort-dir data/cohorts/mimic_prec \
  --baseline data/cohorts/mimic_prec/jit_test_pred.csv \
  --adapted data/cohorts/mimic_prec/jit_raco_test_pred.csv
```

ResNet-50, from the Python 3.9 environment:

```bash
python3.9 scripts/predict_heartwise_base64.py \
  --csv data/cohorts/mimic_pop/tta_test.csv \
  --signals-dir originbase64_mimic \
  --output-csv data/cohorts/mimic_pop/heartwise_test_pred.csv \
  --dataset MIMIC \
  --weights-dir weights/heartwise_ecgAI_AF_MHI
```

Repeat for the calibration file, the repository file, and MIMIC-Prec. `--dataset MIMIC` applies the MIMIC z-score. The base64 files are already in model lead order, so do not pass `--raw-mimic-order`. Name the repository output `heartwise_train_pred.csv`.

EfficientNetV2, from the Python 3.12 environment:

```bash
python scripts/predict_efficientnet_base64.py \
  --csv data/cohorts/mimic_pop/tta_test.csv \
  --signals-dir originbase64_mimic \
  --output-csv data/cohorts/mimic_pop/jit_test_pred.csv \
  --weights weights/efficientnetv2_afib_5y/afib_5y.pt
```

Repeat for `tta_calibrate.csv` (`jit_calibrate_pred.csv`) and `tta_train_unlabeled.csv` (`jit_train_pred.csv`), then for MIMIC-Prec. Stored microvolt values are divided by 1000 and multiplied by `1/0.0048`. This scale is not applied to the SSL encoder.

SSL embeddings use the stored base64 array directly, transposed to `(12, 2500)`. This step needs the `fairseq_signals/` checkout and `weights/SSL_Pretrained_model/SSL_pretrained.pt` from the Weights section. No extra gain is applied.

```bash
python code/extract_ssl.py --cohort-dir data/cohorts/mimic_pop
python code/extract_ssl.py --cohort-dir data/cohorts/mimic_prec
```

Each command writes `train.npy`, `test.npy`, and `calibrate.npy` into that cohort directory. `code/run_holdout_racoknn.py` reads `calibrate.npy` with the calibration specialist scores. Without it, fusion on the calibration set cannot be fit.

### 4. Tables and figures

`code/build_score_cache.py` reads the cohort tables, the three prediction files for each model, and the three embedding files. It writes `result/score_cache/MIMIC-Pop_ResNet-50.npz` and the other three MIMIC pairs. MH-MUSE cache files, when you have them, use the same keys and the names `MH-MUSE_ResNet-50.npz` and `MH-MUSE_EfficientNetV2.npz`.

```bash
python code/build_score_cache.py
python code/figures/make_figures.py
python code/figures/make_tsne_figure.py
python code/compute_complete_tables.py
```

`compute_complete_tables.py` writes `result/complete_metrics_and_tables.json`. It skips a cohort whose score cache or embeddings are absent, so a MIMIC-only run does not require MH-MUSE. `make_figures.py` writes Figures 2–5 and the calibration-component figure into `result/`. Figure 1 is the image in the Method section. Death dates are read from `data/mimic-iv/hosp`. MH-MUSE embeddings, when you have them, go in `data/cohorts/mh_muse/`.

`code/reported_analyses.py` is the entry point for the other reported analyses. Point `--cohort-dir` at `data/cohorts/mimic_pop` or `mimic_prec`, and `--prefix` at `heartwise` or `jit`. A new public split will not match the manuscript counts.

```bash
python code/reported_analyses.py --cohort-dir data/cohorts/mimic_pop --prefix heartwise ablation
python code/reported_analyses.py --cohort-dir data/cohorts/mimic_pop --prefix heartwise controls --other-cohort data/cohorts/mh_muse
python code/reported_analyses.py --cohort-dir data/cohorts/mimic_pop --prefix heartwise comparators
python code/reported_analyses.py --cohort-dir data/cohorts/mimic_pop --prefix heartwise repository --positives 100
python code/reported_analyses.py --cohort-dir data/cohorts/mimic_pop --prefix heartwise hyperparameters
python code/reported_analyses.py --cohort-dir data/cohorts/mimic_pop --prefix heartwise calibration-size
python code/reported_analyses.py --cohort-dir data/cohorts/mimic_pop --prefix heartwise windows
python code/reported_analyses.py --cohort-dir data/cohorts/mimic_pop --prefix heartwise subgroups
python code/reported_analyses.py --cohort-dir data/cohorts/mimic_pop --prefix heartwise calibration-fit
python code/reported_analyses.py --cohort-dir data/cohorts/mimic_pop --prefix heartwise clinical
python code/charge_af.py
python code/reported_analyses.py --cohort-dir data/cohorts/mh_muse --prefix heartwise muse-era --years 2017,2018,2019,2020,2021
```

`ablation` is Table 3. `controls` is farthest-neighbor search, and mismatched-site search when `--other-cohort` is set. `comparators` is T3A, LAME, AdaNPC, and the MSP gate. `repository` repeats smaller repositories and, with `--positives`, holds the number of outcome-positive repository ECGs fixed. `hyperparameters` is the Table S7 grid. `calibration-size` refits Platt scaling on smaller calibration sets. `windows` drops events inside 30 and 90 days and, when `patients.csv.gz` is present, drops competing deaths within 1,825 days. `subgroups` is age and sex, plus race from the latest admission. `calibration-fit` is the Table S8 intercept, slope, and integrated calibration index on Platt scores. `clinical` is CHA₂DS₂-VASc. `code/charge_af.py` is CHARGE-AF and the age-and-sex model. `muse-era` restricts MH-MUSE to the listed acquisition years and drops repository ECGs from the first test ECG onward. That command needs `ecg_time` on the MH-MUSE tables. The submitted MH-MUSE negatives and positives do not share acquisition years, so a same-era slice can leave one class empty and AUROC undefined.

### 5. Ten MIMIC traces

After `originbase64_mimic/` and `data/cohorts/mimic_pop/tta_test.csv` exist:

```bash
python prepare_mimic_samples.py
python predict_samples.py
python3.9 predict_samples.py --skip-efficientnet
```

`prepare_mimic_samples.py` copies the first five negatives and the first five positives into `examples/mimic_samples/sample_01.base64` through `sample_10.base64`. Scores are written to `examples/predictions.csv`. These ten files are a smoke test, not the test-set AUROC.

## Thanks

- [MIMIC-IV](https://physionet.org/content/mimiciv/2.2/) and [MIMIC-IV-ECG](https://physionet.org/content/mimic-iv-ecg/1.0/) for the waveforms and hospital tables.
- [DeepECG_Docker](https://github.com/HeartWise-AI/DeepECG_Docker) and [DeepECG-SSL-finetune](https://github.com/HeartWise-AI/DeepECG-SSL-finetune) for the EfficientNetV2 checkpoint and the DeepECG-SSL encoder.

## License

This repository is released under the MIT License. See [LICENSE](LICENSE). The MIMIC-IV data, the specialist-model weights, and the DeepECG-SSL encoder remain under their own terms.
