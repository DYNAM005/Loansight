"""
test_api.py
-----------
Basic test suite for the LoanSight API, using Flask's test client
(no live server/network needed).

Run:
    python -m pytest tests/test_api.py -v
    (from the loansight/ project root)
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import app as loansight_app


VALID_APPLICATION = {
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
    "past_delinquencies": 0,
}


def get_client():
    loansight_app.app.testing = True
    return loansight_app.app.test_client()


def test_health():
    client = get_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_model_info():
    client = get_client()
    resp = client.get("/model-info")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "model_name" in data
    assert "features" in data


def test_predict_valid_low_risk_applicant():
    client = get_client()
    resp = client.post("/predict", json=VALID_APPLICATION)
    assert resp.status_code == 200
    data = resp.get_json()
    assert 0.0 <= data["default_probability"] <= 1.0
    assert data["prediction"] in ("LOW_RISK", "HIGH_RISK")
    assert data["risk_band"] in ("LOW", "MODERATE", "HIGH", "VERY_HIGH")
    print("Low-risk profile ->", data)


def test_predict_high_risk_applicant():
    client = get_client()
    risky = dict(VALID_APPLICATION)
    risky.update({
        "credit_score": 420,
        "employment_type": "UNEMPLOYED",
        "employment_years": 0.2,
        "existing_monthly_debt": 40000,
        "past_delinquencies": 4,
        "loan_amount": 1200000,
        "annual_income": 350000,
    })
    resp = client.post("/predict", json=risky)
    assert resp.status_code == 200
    data = resp.get_json()
    print("High-risk profile ->", data)
    assert data["default_probability"] > 0.3


def test_predict_missing_field():
    client = get_client()
    incomplete = dict(VALID_APPLICATION)
    del incomplete["credit_score"]
    resp = client.post("/predict", json=incomplete)
    assert resp.status_code == 422
    data = resp.get_json()
    assert "credit_score" in str(data["details"])


def test_predict_invalid_type_value():
    client = get_client()
    bad = dict(VALID_APPLICATION)
    bad["employment_type"] = "ASTRONAUT"
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422


def test_predict_non_json_body():
    client = get_client()
    resp = client.post("/predict", data="not json")
    assert resp.status_code == 400


def test_predict_batch():
    client = get_client()
    resp = client.post("/predict/batch", json={"applications": [VALID_APPLICATION, VALID_APPLICATION]})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["count"] == 2
    assert len(data["results"]) == 2


def test_predict_batch_empty():
    client = get_client()
    resp = client.post("/predict/batch", json={"applications": []})
    assert resp.status_code == 400


def test_404():
    client = get_client()
    resp = client.get("/nonexistent")
    assert resp.status_code == 404


if __name__ == "__main__":
    # Allow running as a plain script too, printing results
    import traceback
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    passed, failed = 0, 0
    for t in tests:
        try:
            t()
            print(f"PASS: {t.__name__}")
            passed += 1
        except Exception:
            print(f"FAIL: {t.__name__}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
