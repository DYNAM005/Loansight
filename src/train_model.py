"""
train_model.py
---------------
Trains and evaluates loan-default risk models, selects the best by
ROC-AUC on a held-out test set, and persists the full pipeline
(preprocessing + model) as a single artifact so the API only needs
to load one file and call .predict_proba() on raw feature dicts.

Run:
    python train_model.py --data ../data/raw_loans.csv --out ../model/loansight_model.joblib
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    accuracy_score, confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.append(str(Path(__file__).resolve().parent))
from preprocess import build_preprocessor, ALL_FEATURES, TARGET


def evaluate(model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    preds = model.predict(X_test)
    return {
        "roc_auc": roc_auc_score(y_test, proba),
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Train LoanSight risk model")
    parser.add_argument("--data", type=str, default="../data/raw_loans.csv")
    parser.add_argument("--out", type=str, default="../model/loansight_model.joblib")
    parser.add_argument("--metrics-out", type=str, default="../model/metrics.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    X = df[ALL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=y
    )

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=5,
            class_weight="balanced", random_state=args.seed, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.08, random_state=args.seed
        ),
    }

    results = {}
    fitted_pipelines = {}

    for name, clf in candidates.items():
        pipe = Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", clf),
        ])
        pipe.fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test)
        results[name] = metrics
        fitted_pipelines[name] = pipe
        print(f"\n=== {name} ===")
        for k, v in metrics.items():
            if k != "confusion_matrix":
                print(f"  {k}: {v:.4f}")
        print(f"  confusion_matrix: {metrics['confusion_matrix']}")

    best_name = max(results, key=lambda n: results[n]["roc_auc"])
    best_pipe = fitted_pipelines[best_name]
    best_metrics = results[best_name]

    print(f"\nBest model: {best_name} (ROC-AUC={best_metrics['roc_auc']:.4f})")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": best_pipe,
        "model_name": best_name,
        "features": ALL_FEATURES,
    }, out_path)
    print(f"Saved model -> {out_path}")

    metrics_path = Path(args.metrics_out)
    with open(metrics_path, "w") as f:
        json.dump({
            "best_model": best_name,
            "all_results": results,
            "n_train": len(X_train),
            "n_test": len(X_test),
        }, f, indent=2)
    print(f"Saved metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
