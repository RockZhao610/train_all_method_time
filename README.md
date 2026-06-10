# Motor Imagery Offline Decoding — Multi-Method Comparison

Offline pipeline for **binary motor imagery (MI)** decoding on compound-limb tasks (**LLRA vs RLLA**), with optional comparison of:

- CSP + KNN  
- FBCSP + KNN  
- SSCSP + KNN  
- **EEGNet**

Reference paradigm: Ma et al., *IEEE TNSRE*, 2023 (compound upper/lower limb MI).

> **Privacy note:** This repository contains **code and documentation only**. EEG data, subject identifiers, and local file paths are **not** included. Configure paths and batch jobs on your machine before running.

---

## Features

| Feature | Description |
|---------|-------------|
| Subject-specific training | One model per participant; no cross-subject pooling |
| Subject-specific time window | `crop_tmin = BestTps + 0.5 s`, fixed **2 s** length (from prior EEGNet time-point search) |
| Evaluation | 80/20 stratified hold-out + **5-fold** `StratifiedKFold` on the training pool |
| Method switch | `EEGNET_ONLY = True` runs EEGNet only; `False` runs selected methods in `RUN_METHODS` |
| Runtime logging | Per-fold pipeline time + batch wall-clock summary (`project_runtime_summary.csv`) |
| Timestamped outputs | Results folder `results_multimethod_compare_{ddhhss}/` |

---

## Requirements

- Python 3.8+  
- [MNE-Python](https://mne.tools/) ≥ 1.0  
- scikit-learn  
- TensorFlow 2.x (GPU optional, used for EEGNet)  
- pandas, numpy, joblib  

Example environment:

```bash
conda create -n mi-decode python=3.10
conda activate mi-decode
pip install mne scikit-learn tensorflow pandas numpy joblib
```

---

## Data layout (configure locally)

Place preprocessed epoch FIF files as:

```text
{DATA_ROOT}/{subject_id}/{subject_id}/{session_id}/fifdata/
  S1_1_59chs_-epo.fif   → class LLRA
  S1_2_59chs_-epo.fif   → class RLLA
```

Edit in `Test_model.py`:

```python
SHUJU_ROOT = r"path/to/your/data_root"   # or set env MI_DATA_ROOT

BATCH_JOBS = [
    ("subj01", "sess01"),   # paper label S1
    ("subj02", "sess01"),   # S2
    # ...
]

SUBJECT_S_LABEL = {
    "subj01": "S1",
    "subj02": "S2",
    # ...
}
```

`S_LABEL_BEST_TPS` maps paper labels **S1–S11** to BestTps (seconds); decoding window:

```text
crop_tmin = BestTps + 0.5
crop_tmax = crop_tmin + 2.0
```

---

## Quick start

```bash
# Optional: set data root via environment variable
export MI_DATA_ROOT=/path/to/data    # Linux/macOS
# set MI_DATA_ROOT=D:\path\to\data   # Windows

python Test_model.py
```

At startup the script prints active methods, e.g.:

```text
运行方法: EEGNet (EEGNET_ONLY)
本次运行时间戳 (ddhhss): 091113
```

---

## Method switch

```python
EEGNET_ONLY = True   # only EEGNet (fast)
EEGNET_ONLY = False  # use RUN_METHODS

RUN_METHODS = ("CSP_KNN", "FBCSP_KNN", "SSCSP_KNN", "EEGNet")
```

---

## Preprocessing (all methods)

- Band-pass **1–30 Hz**  
- Resample **128 Hz**  
- **59 channels**, no channel dropping  
- No additional CAR / baseline in script (assume FIF already preprocessed if needed)  
- Per-subject crop window (BestTps + 0.5, length 2 s)

---

## Methods summary

| Method | Band / features | Classifier |
|--------|-----------------|------------|
| CSP_KNN | 4–30 Hz, CSP(4), SelectKBest(4) | KNN, GridSearch `n_neighbors ∈ {3,4,5}` |
| FBCSP_KNN | 6 sub-bands 4–28 Hz, MIBIF k=4 | KNN |
| SSCSP_KNN | 29×1 Hz bands 1–30 Hz; band chosen on **train+val** | KNN |
| EEGNet | End-to-end CNN, 50 epochs, batch 32, Adam lr=0.001 | softmax |

SSCSP band selection uses validation accuracy **within each CV fold**; the held-out test set is **not** used for band selection.

---

## Output files

```text
{DATA_ROOT}/results_multimethod_compare_{ddhhss}/
  all_subjects_method_summary.csv
  project_runtime_summary.csv
  project_method_runtime.csv
  project_runtime_report.txt

{DATA_ROOT}/{subject}/{subject}/{session}/results_multimethod_compare_{ddhhss}/
  subject_window.csv              # BestTps, crop_tmin/tmax
  method_comparison_summary.csv
  metrics_per_method_fold.csv
  timing_per_fold.csv
  subject_runtime.csv
  training_cv_method_report.txt
  eegnet/fold_*.keras             # if EEGNet enabled
  csp_knn|fbcsp_knn|sscsp_knn/    # if CSP methods enabled
```

**CSV columns (summary):** `test_acc_mean_pct`, `test_acc_std_pct`, `val_acc_mean_pct`, `train_time_*_sec`, `subject_wall_sec`, `pipeline_sum_sec`, etc.

---

## Differences vs Ma et al. 2023 (state in your paper)

| Item | Ma et al. | This pipeline |
|------|-----------|---------------|
| Feature window | cue + **1–4 s** | **BestTps + 0.5**, 2 s length |
| Sampling rate | 512 Hz | 128 Hz |
| CV | 10-fold | 5-fold + 20% hold-out test |
| Classifiers | SVM, KNN, RF | KNN only (EEGNet added) |
| Channels | 56 (motor subset) | 59 (full cap) |
| Fisher / Q3 channel analysis | Yes | Not implemented |

---

## Cross-validation protocol (for Methods section)

For each subject:

1. Stratified **80/20** split → training pool / **independent test** (`random_state=42`).  
2. On the training pool only: **5-fold stratified CV**.  
3. Each fold: fit on 4/5 of pool, validate on 1/5; report metrics on the **same fixed 20% test** trials.  
4. Report test accuracy **mean ± SD** over 5 folds.

No multi-subject pooled training.

---

## Runtime fields

| Column | Meaning |
|--------|---------|
| `train_pipeline_sec` | One fold: fit + val predict + test predict |
| `pipeline_sum_sec` | Sum over all method×fold runs for one subject |
| `subject_wall_sec` | Total wall time for one subject (includes I/O) |
| `project_wall_sec` | Total wall time for entire batch |

---

## License & citation

Code provided for research use. If you use this pipeline, please cite:

- Ma R., Chen Y.-F., Jiang Y.-C., Zhang M., *A New Compound-Limbs Paradigm Integrating Upper-Limb Swing Improves Lower-Limb Stepping Intention Decoding From EEG*, IEEE TNSRE, 2023.

---

## Changelog

- Subject-specific **BestTps + 0.5** windows  
- **`EEGNET_ONLY`** method switch  
- Batch **runtime** CSV/report  
- Timestamped result directories  
