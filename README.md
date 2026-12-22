# Obesity digital twin: MBSAQIP 2017-2024 reproducible pipeline

One command per step reproduces every Excel workbook and figure from the raw MBSAQIP PUF files
(2017-2024, eight years). No patient-level data, outputs or models are stored in this repo
(`.gitignore` blocks them); each teammate runs the code on their own licensed copy of the data.

## 1. Point the code at the data
Set one environment variable to the folder that contains `MBSAQIP_PUF_2017 ... MBSAQIP_PUF_2024`:

    export DTWIN_DATA_ROOT="/path/to/MBSAQIP_organized"        # Windows: setx DTWIN_DATA_ROOT "D:\Data\..."
    export DTWIN_OUTPUT_DIR="/path/to/outputs"                  # optional (default ./outputs)
    export DTWIN_MODEL_DIR="/path/to/models"                    # optional (default ./models)

Expected files per year: `MBSAQIP_PUF_<yr>/MBSAQIP_PUF_<yr>_TXT/<yr>_MBSAQIP_mainfinal.txt`
(2017-2019 also `<yr>_MBSAQIP_bmifinal.txt`, which holds the 30-day outcome); 2023 is
`MBSAQIP_PUF_2023/MBSAQIP_PUF_2023_XLSX/MBSAQIP_PUF_MAIN_2023.xlsx` (converted once, then cached).
The data-use agreement for the MBSAQIP PUF applies: do not share the raw files.

## 2. Install and run
    pip install -r requirements.txt
    python run_pipeline.py              # steps 01 -> 12 (use --from 05, --steps 09 10, --quick for a smoke test)

| Step | Script | What it makes |
|---|---|---|
| 01 | `01_data_loader.py` | Loads/harmonises all eight years (`column_mapping.py`), joins `bmifinal` outcomes 2017-19 -> `excel/01_load_summary.xlsx` |
| 02 | `02_preprocessing.py` | Units, outcome cleaning, abnormal-value flags, severity 0-100 -> `excel/02_flag_summary.xlsx`, flag-rate figure |
| 03 | `03_scoring.py` | Four domain scores (Adiposity, Metabolic, Behavioral, Socio-Environmental) + total -> `excel/03_phenotype_scores.xlsx` |
| 04 | `04_optuna_weight_learning.py`, `04_split_comparison.py` | Optuna weight study + MLP hyper-parameters (optional) |
| 05 | `05_train_model.py` | MLP, trajectories, residuals, ROC |
| 06 | `06_shap_explain.py` | MLP SHAP (global, per-domain, patient) |
| 07 | `07_phenograph_clustering.py` | UMAP + PhenoGraph phenotypes |
| 08 | `08_baseline_models.py` | Mean / carry-forward / Ridge baselines |
| 09 | `09_flag_increment_learning.py` | Year-ahead flag-increment weights: learn year N, apply N+1 (`excel/09_*.xlsx`) |
| 10 | `10_train_ml_and_ensembles.py` | RF + XGBoost (Optuna) + MLP + ensembles E1-E4, bootstrap CIs, 4-tile figure, all-year trend (`--temporal` for the 2024 hold-out) |
| 11 | `11_shap_best_model.py` | Exact TreeSHAP of XGBoost: variable and domain importance |
| 12 | `12_digital_twin_patient.py --patient KEY` | One patient: scores, 0-60 day trajectory, SHAP "why" |
| 13 | `13_publication_figures.py` | Main Figures 3-7 (+ tables in `outputs/tables/`). Figs 5-7 need `python 10_train_ml_and_ensembles.py --temporal` first (2024 held-out test) |
| 14 | `14_select_patient_pair.py` | Chooses example patients X and Y by a documented rule (same sex, age, pre-op BMI and weight; different on the other variables) |
| 15 | `15_patient_example_figures.py` | Patient-example Figures 3, 5, 6, 7 + X/Y comparison table, in `outputs/main figures with the patient example/`. Run `14_select_patient_pair.py` first |

Settings you may change are in `config.py` (weights, flag thresholds, split, seeds). Clinical
definitions and scoring rules are unchanged from the validated engine; step 09 only ADDS an analysis.
Run settings used for the reported results are written into each workbook's `settings`/`notes` sheet.

## 3. Memory / time
Written for a 2-core, 8 GB machine: text columns are stored as categoricals, Excel files hold a
5,000-rows-per-year preview (parquet is the full record; `DTWIN_FULL_EXCEL=1` writes everything).
Step 10 knobs: `DTWIN_OPTUNA_TRIALS`, `DTWIN_TUNE_TRAIN_ROWS`, `DTWIN_RF_MAX_TRAIN`, `DTWIN_N_BOOT`.
