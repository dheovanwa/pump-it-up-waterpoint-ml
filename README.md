# COMP8079041 – Applied Machine Learning (Assignment I)

Exploratory Data Analysis (EDA) and leakage-free data preprocessing pipeline for the DrivenData **Pump It Up: Data Mining the Water Table** dataset.

> **Scope Note:** Assignment I covers repository setup, data audit, EDA, preprocessing pipeline, and model selection planning. Model training is reserved for Assignment II.

## Project Structure

- `dataset/`: Read-only raw CSVs (ignored by Git).
- `data/processed/`: Cleaned stratified splits (`X_train`, `X_val`, `X_test`, `X_train_smote`, `y_*`) and fitted `joblib` artifacts (ignored by Git).
- `notebooks/01_eda_and_preprocessing.ipynb`: Primary Assignment I notebook.
- `src/`: Modular preprocessing components (`preprocessing.py`).
- `requirements.txt`: Python dependencies.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```
