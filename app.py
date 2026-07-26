"""
app.py
------
LoanSight REST API — serves loan-default risk predictions from the
trained model pipeline.

Endpoints:
    GET  /health          -> liveness + model status check
    GET  /model-info       -> metadata about the loaded model
    POST /predict          -> single loan risk prediction
    POST /predict/batch    -> batch predictions (list of applications)

Run:
    python app.py
"""

from flask_cors import CORS
import logging
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

import sys
sys.path.append(str(Path(__file__).resolve().parent / "src"))
from preprocess import ALL_FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES, compute_debt_to_income

# --------------------------------------------------------------------------
# App & logging setup
# --------------------------------------------------------------------------
app = Flask(__name__)
CORS(app)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("loansight")

MODEL_PATH = os.environ.get("LOANSIGHT_MODEL_PATH", str(Path(__file__).parent / "model" / "loansight_model.joblib"))

_model_bundle = None


def load_model():
    global _model_bundle
    if _model_bundle is None:
        if not Path(MODEL_PATH).exists():
            raise FileNotFoundError(
                f"Model artifact not found at {MODEL_PATH}. Run src/train_model.py first."
            )
        _model_bundle = joblib.load(MODEL_PATH)
        logger.info("Loaded model '%s' from %s", _model_bundle["model_name"], MODEL_PATH)
    return _model_bundle


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
REQUIRED_FIELDS = {
    "age": (int, float),
    "annual_income": (int, float),
    "credit_score": (int, float),
    "employment_years": (int, float),
    "employment_type": (str,),
    "home_ownership": (str,),
    "loan_amount": (int, float),
    "loan_term_months": (int, float),
    "loan_purpose": (str,),
    "existing_monthly_debt": (int, float),
    "open_credit_lines": (int, float),
    "past_delinquencies": (int, float),
}

VALID_EMPLOYMENT_TYPES = {"SALARIED", "SELF_EMPLOYED", "BUSINESS_OWNER", "UNEMPLOYED"}
VALID_HOME_OWNERSHIP = {"RENT", "MORTGAGE", "OWN"}
VALID_LOAN_PURPOSES = {"HOME_IMPROVEMENT", "DEBT_CONSOLIDATION", "EDUCATION", "MEDICAL", "BUSINESS", "OTHER"}


def validate_application(data: dict) -> list:
    """Returns a list of human-readable error strings; empty list means valid."""
    errors = []

    for field, types in REQUIRED_FIELDS.items():
        if field not in data:
            errors.append(f"Missing required field: '{field}'")
        elif not isinstance(data[field], types):
            errors.append(f"Field '{field}' must be of type {types}, got {type(data[field]).__name__}")

    if errors:
        return errors  # don't bother range-checking if fields are missing/wrong type

    if not (18 <= data["age"] <= 100):
        errors.append("'age' must be between 18 and 100")
    if data["annual_income"] <= 0:
        errors.append("'annual_income' must be positive")
    if not (300 <= data["credit_score"] <= 900):
        errors.append("'credit_score' must be between 300 and 900")
    if data["employment_years"] < 0:
        errors.append("'employment_years' cannot be negative")
    if data["loan_amount"] <= 0:
        errors.append("'loan_amount' must be positive")
    if data["loan_term_months"] <= 0:
        errors.append("'loan_term_months' must be positive")
    if data["existing_monthly_debt"] < 0:
        errors.append("'existing_monthly_debt' cannot be negative")
    if data["open_credit_lines"] < 0:
        errors.append("'open_credit_lines' cannot be negative")
    if data["past_delinquencies"] < 0:
        errors.append("'past_delinquencies' cannot be negative")
    if data["employment_type"] not in VALID_EMPLOYMENT_TYPES:
        errors.append(f"'employment_type' must be one of {sorted(VALID_EMPLOYMENT_TYPES)}")
    if data["home_ownership"] not in VALID_HOME_OWNERSHIP:
        errors.append(f"'home_ownership' must be one of {sorted(VALID_HOME_OWNERSHIP)}")
    if data["loan_purpose"] not in VALID_LOAN_PURPOSES:
        errors.append(f"'loan_purpose' must be one of {sorted(VALID_LOAN_PURPOSES)}")

    return errors


def build_feature_row(data: dict) -> dict:
    row = dict(data)
    row["debt_to_income"] = compute_debt_to_income(
        data["annual_income"], data["loan_amount"],
        data["loan_term_months"], data["existing_monthly_debt"]
    )
    return {k: row[k] for k in ALL_FEATURES}


def risk_band(probability: float) -> str:
    if probability < 0.10:
        return "LOW"
    elif probability < 0.30:
        return "MODERATE"
    elif probability < 0.55:
        return "HIGH"
    return "VERY_HIGH"


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "service": "LoanSight — Loan Risk Prediction API",
        "status": "running",
        "endpoints": {
            "GET /health": "Liveness and model status check",
            "GET /model-info": "Metadata about the loaded model",
            "POST /predict": "Single loan risk prediction",
            "POST /predict/batch": "Batch predictions (list of applications)",
        },
        "docs": "See README.md in the GitHub repo for request/response schemas",
    }), 200@app.route("/health", methods=["GET"])
def health():
    try:
        bundle = load_model()
        return jsonify({"status": "ok", "model_loaded": True, "model_name": bundle["model_name"]}), 200
    except Exception as e:
        logger.exception("Health check failed")
        return jsonify({"status": "degraded", "model_loaded": False, "error": str(e)}), 503


@app.route("/model-info", methods=["GET"])
def model_info():
    try:
        bundle = load_model()
        return jsonify({
            "model_name": bundle["model_name"],
            "features": bundle["features"],
        }), 200
    except Exception as e:
        logger.exception("Failed to load model info")
        return jsonify({"error": str(e)}), 503


@app.route("/predict", methods=["POST"])
def predict():
    if not request.is_json:
        return jsonify({"error": "Request body must be JSON"}), 400

    data = request.get_json()
    errors = validate_application(data)
    if errors:
        return jsonify({"error": "Validation failed", "details": errors}), 422

    try:
        bundle = load_model()
        pipeline = bundle["pipeline"]

        row = build_feature_row(data)
        X = pd.DataFrame([row])[ALL_FEATURES]

        proba = float(pipeline.predict_proba(X)[0, 1])
        prediction = int(proba >= 0.5)

        response = {
            "default_probability": round(proba, 4),
            "prediction": "HIGH_RISK" if prediction == 1 else "LOW_RISK",
            "risk_band": risk_band(proba),
            "debt_to_income": row["debt_to_income"],
            "model_used": bundle["model_name"],
        }
        logger.info("Prediction served: proba=%.4f band=%s", proba, response["risk_band"])
        return jsonify(response), 200

    except Exception as e:
        logger.exception("Prediction failed")
        return jsonify({"error": "Internal error during prediction", "details": str(e)}), 500


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    if not request.is_json:
        return jsonify({"error": "Request body must be JSON"}), 400

    payload = request.get_json()
    applications = payload.get("applications") if isinstance(payload, dict) else None
    if not isinstance(applications, list) or len(applications) == 0:
        return jsonify({"error": "Body must be {'applications': [ ... ]} with at least one item"}), 400
    if len(applications) > 500:
        return jsonify({"error": "Batch size limited to 500 applications per request"}), 413

    try:
        bundle = load_model()
        pipeline = bundle["pipeline"]

        results = []
        for i, app_data in enumerate(applications):
            errors = validate_application(app_data)
            if errors:
                results.append({"index": i, "error": "Validation failed", "details": errors})
                continue
            row = build_feature_row(app_data)
            X = pd.DataFrame([row])[ALL_FEATURES]
            proba = float(pipeline.predict_proba(X)[0, 1])
            results.append({
                "index": i,
                "default_probability": round(proba, 4),
                "prediction": "HIGH_RISK" if proba >= 0.5 else "LOW_RISK",
                "risk_band": risk_band(proba),
            })

        return jsonify({"count": len(results), "results": results}), 200

    except Exception as e:
        logger.exception("Batch prediction failed")
        return jsonify({"error": "Internal error during batch prediction", "details": str(e)}), 500


@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"error": "Method not allowed"}), 405


if __name__ == "__main__":
    load_model()  # fail fast on startup if model is missing
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
