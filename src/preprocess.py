"""
preprocess.py
-------------
Defines the feature schema and the preprocessing pipeline (imputation,
scaling, one-hot encoding) shared between training and the live API,
so train/serve skew is not possible by construction.
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "credit_score",
    "employment_years",
    "loan_amount",
    "loan_term_months",
    "existing_monthly_debt",
    "open_credit_lines",
    "past_delinquencies",
    "debt_to_income",
]

CATEGORICAL_FEATURES = [
    "employment_type",
    "home_ownership",
    "loan_purpose",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET = "default"


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    return preprocessor


def compute_debt_to_income(annual_income, loan_amount, loan_term_months, existing_monthly_debt):
    """Recompute the debt_to_income ratio the same way the training data does,
    so API callers don't have to pass it in themselves."""
    monthly_income = annual_income / 12
    monthly_installment = loan_amount / loan_term_months
    return round((existing_monthly_debt + monthly_installment) / monthly_income, 3)
