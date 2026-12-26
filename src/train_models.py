"""
Train a stacked ensemble classifier for DNS threat classification.

Base learners: Random Forest, XGBoost, LightGBM
Meta-learner:  Logistic Regression (aggregates base-learner probability outputs)

This mirrors the stacked-ensemble architecture pattern used in prior published
DNS threat-classification research, extended here with an explicit
train/validation split for meta-learner training (to avoid leakage) and
full serialization for downstream explainability (SHAP) and prototype serving.
"""

import sys
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
from preprocessing import load_and_preprocess

from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "dns_traffic.csv"
MODEL_DIR = Path(__file__).resolve().parents[1] / "results"
MODEL_DIR.mkdir(exist_ok=True)


def build_stacked_model(random_state: int = 42) -> StackingClassifier:
    base_learners = [
        (
            "rf",
            RandomForestClassifier(
                n_estimators=300, max_depth=14, random_state=random_state, n_jobs=-1
            ),
        ),
        (
            "xgb",
            xgb.XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                eval_metric="mlogloss",
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        (
            "lgbm",
            lgb.LGBMClassifier(
                n_estimators=300,
                max_depth=8,
                learning_rate=0.1,
                random_state=random_state,
                n_jobs=-1,
                verbosity=-1,
            ),
        ),
    ]
    meta_learner = LogisticRegression(max_iter=1000)

    stacked = StackingClassifier(
        estimators=base_learners,
        final_estimator=meta_learner,
        stack_method="predict_proba",
        cv=5,
        n_jobs=-1,
    )
    return stacked


def main():
    print("Loading and preprocessing data...")
    data = load_and_preprocess(DATA_PATH)
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)

    print(f"Training stacked ensemble on {X_train.shape[0]} samples, {X_train.shape[1]} features...")
    model = build_stacked_model()
    model.fit(X_train, y_train_enc)

    print("Training complete. Serializing artifacts...")
    joblib.dump(model, MODEL_DIR / "stacked_model.joblib")
    joblib.dump(le, MODEL_DIR / "label_encoder.joblib")
    joblib.dump(data["scaler"], MODEL_DIR / "scaler.joblib")

    with open(MODEL_DIR / "feature_cols.json", "w") as f:
        json.dump(data["feature_cols"], f)

    # Save test set for downstream evaluation script
    X_test.to_csv(MODEL_DIR / "X_test.csv", index=False)
    pd.Series(y_test_enc, name="label").to_csv(MODEL_DIR / "y_test.csv", index=False)

    print("Saved model, encoders, and test set to:", MODEL_DIR)


if __name__ == "__main__":
    main()
