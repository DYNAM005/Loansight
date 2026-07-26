"""
generate_data.py
-----------------
Generates a realistic synthetic loan-applicant dataset for LoanSight.

Since the original dataset was lost, this script builds a new one from
first principles: feature distributions are drawn to resemble real-world
credit bureau / loan-application data, and the target (loan default risk)
is generated from a transparent, documented risk function with noise —
so the relationship between features and risk is realistic but not
trivially linear, giving the model something genuine to learn.

Run:
    python generate_data.py --n 8000 --out raw_loans.csv
"""

import argparse
import numpy as np
import pandas as pd


def generate_loans(n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # --- Core applicant features -------------------------------------------------
    age = rng.integers(21, 65, size=n)

    # Annual income (INR), lognormal so most people cluster lower, some earn a lot
    income = rng.lognormal(mean=13.0, sigma=0.55, size=n).clip(150_000, 8_000_000)

    # Credit score, roughly normal, clipped to a 300-900 CIBIL-like range
    credit_score = rng.normal(680, 90, size=n).clip(300, 900)

    # Years employed at current job
    employment_years = rng.exponential(scale=4.5, size=n).clip(0, 40)

    # Loan amount requested
    loan_amount = rng.lognormal(mean=12.2, sigma=0.6, size=n).clip(50_000, 5_000_000)

    # Loan term in months
    loan_term = rng.choice([12, 24, 36, 48, 60, 84, 120], size=n,
                            p=[0.05, 0.1, 0.25, 0.2, 0.2, 0.1, 0.1])

    # Existing monthly debt obligations
    existing_debt = rng.exponential(scale=8000, size=n).clip(0, 150_000)

    # Number of existing open credit lines
    open_credit_lines = rng.poisson(3, size=n).clip(0, 15)

    # Number of past delinquencies (missed payments in last 2 years)
    past_delinquencies = rng.poisson(0.4, size=n).clip(0, 10)

    # Home ownership status
    home_ownership = rng.choice(["RENT", "MORTGAGE", "OWN"], size=n, p=[0.4, 0.4, 0.2])

    # Employment type
    employment_type = rng.choice(
        ["SALARIED", "SELF_EMPLOYED", "BUSINESS_OWNER", "UNEMPLOYED"],
        size=n, p=[0.55, 0.2, 0.2, 0.05]
    )

    # Purpose of loan
    loan_purpose = rng.choice(
        ["HOME_IMPROVEMENT", "DEBT_CONSOLIDATION", "EDUCATION", "MEDICAL", "BUSINESS", "OTHER"],
        size=n, p=[0.2, 0.25, 0.15, 0.1, 0.15, 0.15]
    )

    # --- Derived ratios (real underwriting signals) --------------------------
    monthly_income = income / 12
    monthly_installment = loan_amount / loan_term
    debt_to_income = (existing_debt + monthly_installment) / monthly_income

    df = pd.DataFrame({
        "age": age,
        "annual_income": income.round(2),
        "credit_score": credit_score.round(0),
        "employment_years": employment_years.round(1),
        "employment_type": employment_type,
        "home_ownership": home_ownership,
        "loan_amount": loan_amount.round(2),
        "loan_term_months": loan_term,
        "loan_purpose": loan_purpose,
        "existing_monthly_debt": existing_debt.round(2),
        "open_credit_lines": open_credit_lines,
        "past_delinquencies": past_delinquencies,
        "debt_to_income": debt_to_income.round(3),
    })

    # --- Target: probability of default, from a transparent risk function ------
    # Higher risk: low credit score, high DTI, delinquencies, unemployment,
    # short employment history, large loan relative to income.
    z = (
        -2.20  # intercept, calibrated so baseline default rate ~ 15%
        - 0.010 * (credit_score - 650)
        + 1.60 * (debt_to_income - 0.35)
        + 0.55 * past_delinquencies
        - 0.05 * employment_years
        + 0.35 * (employment_type == "UNEMPLOYED").astype(int)
        + 0.12 * (employment_type == "SELF_EMPLOYED").astype(int)
        - 0.15 * (home_ownership == "OWN").astype(int)
        + 0.20 * (loan_amount / income)
        - 0.02 * (age - 40) * 0.05
    )
    prob_default = 1 / (1 + np.exp(-z))
    noise = rng.normal(0, 0.05, size=n)
    prob_default = np.clip(prob_default + noise, 0.01, 0.99)

    default = rng.binomial(1, prob_default)
    df["default"] = default  # 1 = defaulted / high risk, 0 = repaid / low risk

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic LoanSight dataset")
    parser.add_argument("--n", type=int, default=8000, help="Number of records")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", type=str, default="raw_loans.csv", help="Output CSV filename")
    args = parser.parse_args()

    df = generate_loans(args.n, args.seed)
    out_path = args.out
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} records -> {out_path}")
    print(f"Default rate: {df['default'].mean():.2%}")
