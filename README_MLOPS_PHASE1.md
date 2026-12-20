# CreditLens MLOps — Phase 1: Reproducible Training

This branch introduces a modular training entry point while preserving the existing Streamlit/FastAPI application and its current model artifact. The legacy application is not changed in this phase.

## Training layout

- `src/credit_risk/data.py`: dataset loading and stratified train/validation/test split.
- `src/credit_risk/features.py`: feature engineering based on the original notebook.
- `src/credit_risk/preprocessing.py`: fold-fitted imputation, winsorization, encoding and scaling.
- `src/credit_risk/train.py`: XGBoost randomized search, validation threshold selection, holdout evaluation and artifact export.
- `tests/test_features.py`: initial unit tests for feature engineering and preprocessing.

## Dataset setup

Download the Home Credit Default Risk `application_train.csv` file and place it at:

```text
data/application_train.csv
```

The dataset is not committed to this repository.

## Install and run (Windows PowerShell)

From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install pytest
$env:PYTHONPATH = "src"
pytest -q
python -m credit_risk.train --data data/application_train.csv --n-iter 10 --cv 3
```

The run writes `artifacts/credit_risk_pipeline.joblib` and `artifacts/metrics.json`. These are new training artifacts; the current API continues using `credit1_risk_model.pkl` until the serving integration phase.

## Methodology notes

- Splits are stratified and default to 64% train, 16% validation and 20% test.
- Feature engineering and preprocessing are inside the estimator pipeline, so imputers, category encoders, scaling and winsorization are fitted independently inside each cross-validation fold.
- XGBoost uses a training-derived `scale_pos_weight` rather than applying SMOTE before cross-validation.
- The decision threshold is selected using validation F1. The test set is used only for final evaluation.
- The original notebook is retained as the exploratory research record.
