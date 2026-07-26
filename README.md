# LoanSight — Loan Risk Prediction API

A REST API that predicts loan default risk from applicant data, built with
scikit-learn and Flask. Rebuilt from scratch with a cleaner architecture,
model comparison/selection, input validation, and test coverage.

## What changed from the original version

- **Model selection, not a single guess.** Trains logistic regression,
  random forest, and gradient boosting; picks the best by ROC-AUC on a
  held-out test set instead of shipping whatever was trained first.
- **No train/serve skew.** Preprocessing (imputation, scaling, one-hot
  encoding) lives in one shared module (`src/preprocess.py`) used by both
  training and the API, wrapped in a single sklearn `Pipeline` that's
  persisted as one artifact.
- **Real input validation.** Every field is type- and range-checked with
  specific error messages (HTTP 422) before it ever reaches the model.
- **Batch endpoint.** `/predict/batch` scores up to 500 applications in
  one call.
- **Structured logging + health checks** for actual deployability.
- **10 automated tests** covering health, validation, low/high-risk
  predictions, batch scoring, and error paths.

## Project structure

```
loansight/
├── app.py                  # Flask REST API
├── requirements.txt
├── data/
│   ├── generate_data.py    # synthetic dataset generator (see note below)
│   └── raw_loans.csv       # generated training data
├── src/
│   ├── preprocess.py       # shared feature schema + preprocessing pipeline
│   └── train_model.py      # trains, evaluates, and selects the best model
├── model/
│   ├── loansight_model.joblib  # trained pipeline (preprocessing + model)
│   └── metrics.json            # evaluation metrics for all candidate models
└── tests/
    ├── conftest.py
    └── test_api.py
```

## About the dataset

The original dataset was lost along with the rest of the project. Rather
than fabricate a claim about a dataset that no longer exists, this version
generates a **synthetic but realistic** dataset (`data/generate_data.py`):
feature distributions are modeled on real credit-bureau/loan-application
data (income, CIBIL-style credit score, DTI ratio, delinquency history,
etc.), and the target is produced by a documented, transparent risk
function with noise — so the model has a genuine, non-trivial pattern to
learn rather than a hand-picked mapping.

**If you have your real historical loan data**, drop it in as a CSV with
the same columns (see `src/preprocess.py` for the exact schema) and rerun
`train_model.py` — everything downstream works unchanged.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### 1. Generate data (or supply your own CSV with the same schema)

```bash
cd data
python generate_data.py --n 8000 --out raw_loans.csv
```

### 2. Train the model

```bash
cd ../src
python train_model.py --data ../data/raw_loans.csv --out ../model/loansight_model.joblib
```

This prints ROC-AUC, accuracy, precision, recall, F1, and a confusion
matrix for each candidate model, then saves the best one.

**Current results** (synthetic data, 8,000 records, 80/20 split):

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression (selected) | 0.804 | 0.71 | 0.29 | 0.73 | 0.42 |
| Random Forest | 0.787 | 0.84 | 0.43 | 0.45 | 0.44 |
| Gradient Boosting | 0.785 | 0.87 | 0.63 | 0.21 | 0.31 |

Logistic regression was selected on ROC-AUC. Note it trades precision for
much higher recall — for a lending risk model, catching more true
defaulters (recall) is usually worth more false positives, but swap the
selection metric in `train_model.py` if your priorities differ (e.g.
optimize `f1` or `precision` instead).

### 3. Run the API

```bash
cd ..
python app.py
```

Server starts on `http://0.0.0.0:5000`. For production, run behind a WSGI
server instead of Flask's dev server, e.g.:

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### 4. Run tests

```bash
python -m pytest tests/test_api.py -v
```

## API Reference

### `GET /health`
```json
{"status": "ok", "model_loaded": true, "model_name": "logistic_regression"}
```

### `GET /model-info`
```json
{"model_name": "logistic_regression", "features": ["age", "annual_income", ...]}
```

### `POST /predict`

Request:
```json
{
  "age": 32,
  "annual_income": 900000,
  "credit_score": 720,
  "employment_years": 5,
  "employment_type": "SALARIED",
  "home_ownership": "MORTGAGE",
  "loan_amount": 300000,
  "loan_term_months": 36,
  "loan_purpose": "HOME_IMPROVEMENT",
  "existing_monthly_debt": 5000,
  "open_credit_lines": 3,
  "past_delinquencies": 0
}
```

Response:
```json
{
  "default_probability": 0.1931,
  "prediction": "LOW_RISK",
  "risk_band": "MODERATE",
  "debt_to_income": 0.178,
  "model_used": "logistic_regression"
}
```

`employment_type`: `SALARIED | SELF_EMPLOYED | BUSINESS_OWNER | UNEMPLOYED`
`home_ownership`: `RENT | MORTGAGE | OWN`
`loan_purpose`: `HOME_IMPROVEMENT | DEBT_CONSOLIDATION | EDUCATION | MEDICAL | BUSINESS | OTHER`

Validation errors return `422` with a `details` array of specific problems.
Malformed/non-JSON bodies return `400`.

### `POST /predict/batch`

Request: `{"applications": [ {...}, {...} ]}` (max 500 items)

Response includes per-item results, with per-item validation errors instead
of failing the whole batch.

## Deploying

Any host that runs a Flask/WSGI app works (Render, Railway, Fly.io, EC2,
etc.). Set `PORT` env var if the platform requires a specific port, and
`LOANSIGHT_MODEL_PATH` if you store the model artifact elsewhere.
