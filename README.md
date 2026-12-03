# COMP8079041 – Applied Machine Learning (Assignment I)

Exploratory Data Analysis (EDA) and leakage-free data preprocessing pipeline for the DrivenData **Pump It Up: Data Mining the Water Table** dataset.

> **Scope Note:** Assignment I strictly covers repository setup, data quality audit, EDA, preprocessing pipeline, and model selection planning. **No machine learning models are trained in this phase**; training and evaluation are reserved for Assignment II.

## Project Structure

```text
.
├── dataset/                              # Read-only raw Kaggle/DrivenData CSVs (gitignored)
├── data/processed/                       # Exported splits & joblib artifacts (gitignored)
├── notebooks/
│   └── 01_eda_and_preprocessing.ipynb    # Primary Assignment I deliverable (Sections A–C)
├── src/
│   ├── __init__.py
│   └── preprocessing.py                  # Leakage-free sklearn Pipeline & custom transformers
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

1. **Duplicate File Audit:** SHA-256 checksums confirmed `training_features.csv == Training set values.csv` (59,400 × 40), `training_labels.csv == Training set labels.csv` (59,400 × 2), and `testing_features.csv == Test set values.csv` (unlabeled holdout).
2. **Disguised Missing Values:** Replaced `longitude == 0` and Null Island `latitude > -0.01` (1,812 rows), `gps_height == 0` (20,438 rows, preserving 1,496 valid negative coastal elevations), `construction_year == 0` (20,709 rows), and `"0"`/`"none"` tokens in `funder`/`installer` using hierarchical `(region, district_code) -> region -> global` medians fit strictly on the 70% training split.
3. **Feature Engineering & Pruning:** Dropped 15 constant/redundant/noisy columns (`id`, `recorded_by`, `num_private`, `wpt_name`, `scheme_name`, `region_code`, and 1-to-1/coarser duplicate groupings), and derived `year_recorded`, `month_recorded`, and `pump_age` (clipped at 0).
4. **Outlier Handling, Encoding & Scaling:** Applied `safe_log1p` + `RobustScaler` to zero-inflated skewed numericals (`amount_tsh`, `population`), `FrequencyEncoder` + `RobustScaler` to 5 high-cardinality columns, and `OneHotEncoder` to 13 low-cardinality columns (`149` final features).
5. **Stratified Splits & Imbalance Artifacts (`data/processed/`):**
   - `X_train.csv` / `y_train.csv` (`41,580` rows, 70%)
   - `X_val.csv` / `y_val.csv` (`8,910` rows, 15%)
   - `X_test.csv` / `y_test.csv` (`8,910` rows, 15%)
   - `X_train_smote.csv` / `y_train_smote.csv` (`67,743` rows, `22,581` per class — SMOTE applied strictly to train)
   - `preprocessor.joblib`, `label_encoder.joblib`, `class_weights.joblib` (`0.6138`, `4.5864`, `0.8675`)

## Assignment II Model Roadmap (Planned Only)

1. **Random Forest (RF)** — *Domejean (2020), "Pump it Up: Data Mining the Water Table" (ResearchGate)*
2. **XGBoost** — *Domejean (2020); "Pump It Up: Predict Water Pump Status using Attentive Tabular Learning" (ResearchGate, 2023)*
3. **TabNet (with Focal Loss)** — *"Pump It Up: Predict Water Pump Status using Attentive Tabular Learning" (ResearchGate, 2023)*
