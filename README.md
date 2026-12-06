# COMP8079041 – Applied Machine Learning (Assignment I)

Exploratory Data Analysis (EDA) and leakage-free data preprocessing pipeline for the DrivenData **Pump It Up: Data Mining the Water Table** dataset.

## Project Structure

```text
.
├── dataset/                              # Read-only raw Kaggle/DrivenData CSVs (gitignored)
├── data/processed/                       # Exported splits & joblib artifacts (gitignored)
├── docs/
│   ├── angka_terbaru.md                  # Updated post-deduplication/SMOTENC numerical summary table
│   ├── revisi_laporan.md                 # Factual revision guide for the Assignment I report
│   └── revisi_laporan_v2.md              # Round-2 revision guide for the Assignment I report
├── notebooks/
│   └── 01_eda_and_preprocessing.ipynb    # Primary Assignment I deliverable (Sections A–C)
├── reports/figures/                      # 200 dpi figures exported from the notebook
├── src/
│   ├── __init__.py
│   └── preprocessing.py                  # Leakage-free sklearn Pipeline, custom transformers & SMOTENC
├── requirements.txt
└── README.md
```

## Environment Setup & Reproduction

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_and_preprocessing.ipynb
```

## Key Assignment I Findings & Pipeline Summary

1. **Duplicate File & Row Audit:** SHA-256 checksums confirmed `training_features.csv == Training set values.csv` (59,400 rows, 40 columns), `training_labels.csv == Training set labels.csv` (59,400 rows, 2 columns), and `testing_features.csv == Test set values.csv` (unlabeled holdout). Feature-duplicate inspection excluding `id` identified 35 duplicate groups (72 rows: 34 identical-label groups with 36 extra rows, 1 conflicting-label group `id=58343` vs `id=498`); deduplicating before splitting yields **59,363 rows**.
2. **Disguised Missing Values & Binary Indicator Flags:** Computed 5 `float64` binary flags (`FLAG_COLS`: `amount_tsh_is_zero`, `population_is_zero`, `construction_year_missing`, `gps_height_missing`, `gps_coord_missing`) prior to replacement/imputation. Replaced `longitude == 0` and Null Island `latitude > -0.01` (1,776 rows post-deduplication), `gps_height == 0` (20,401 rows, preserving 1,496 valid negative coastal elevations), `construction_year == 0` (20,672 rows), and `"0"`/`"none"` tokens in `funder`/`installer` using hierarchical `(region, district_code)` to `region` to global medians fit strictly on the 70% training split.
3. **Feature Engineering & Composite Location Pruning:** Dropped 15 constant/redundant/noisy columns (`DROP_COLS`) plus `date_recorded` and `district_code` (retained only for hierarchical median imputation after constructing composite `region_district = region + "_" + district_code` in `LOW_CARD_COLS`), and derived `year_recorded`, `month_recorded`, and `pump_age` (clipped at 0).
4. **Outlier Handling, Encoding & Scaling:** Retained zero values in `amount_tsh` and `population` alongside `*_is_zero` flags, applied `safe_log1p` + `RobustScaler` to skewed numericals, `FrequencyEncoder` + `RobustScaler` to 5 high-cardinality columns, `OneHotEncoder` to 13 low-cardinality columns (including `region_district`), and `passthrough` to `FLAG_COLS` (**266** final `float32` features).
5. **Stratified Splits & Imbalance Artifacts (`data/processed/`):**
   - `X_train.csv` / `y_train.csv` (`41,554` rows, 70%)
   - `X_val.csv` / `y_val.csv` (`8,904` rows, 15%)
   - `X_test.csv` / `y_test.csv` (`8,905` rows, 15%)
   - `X_train_smotenc.csv` / `y_train_smotenc.csv` (`67,695` rows, `22,565` per class; `make_smotenc_train` applied strictly to train with 0% fractional OHE/FLAG values)
   - `preprocessor.joblib`, `label_encoder.joblib`, `class_weights.joblib` (`0.6138`, `4.5865`, `0.8674`)
