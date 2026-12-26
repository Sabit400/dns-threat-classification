"""
Preprocessing pipeline for the DNS Threat Classification project.

Steps:
1. Missing value imputation (median for numeric, mode for categorical)
2. Categorical encoding (one-hot)
3. Feature scaling (StandardScaler)
4. Class balancing via SMOTE (train split only, to avoid data leakage)
"""

from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

NUMERIC_FEATURES = [
    "packet_length",
    "domain_entropy",
    "query_rate_per_sec",
    "ttl",
    "subdomain_count",
    "nxdomain_ratio",
    "session_duration_sec",
    "anomaly_score",
]
CATEGORICAL_FEATURES = ["protocol", "traffic_type", "device_type"]
TARGET = "label"


def load_and_preprocess(csv_path: str, test_size: float = 0.3, random_state: int = 42):
    df = pd.read_csv(csv_path)

    # Impute
    for col in NUMERIC_FEATURES:
        df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].fillna(df[col].mode()[0])

    # One-hot encode categoricals
    df_encoded = pd.get_dummies(df, columns=CATEGORICAL_FEATURES, drop_first=True)

    feature_cols = [c for c in df_encoded.columns if c != TARGET]
    X = df_encoded[feature_cols]
    y = df_encoded[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Scale numeric features (fit on train only)
    scaler = StandardScaler()
    X_train[NUMERIC_FEATURES] = scaler.fit_transform(X_train[NUMERIC_FEATURES])
    X_test[NUMERIC_FEATURES] = scaler.transform(X_test[NUMERIC_FEATURES])

    # SMOTE on training data only
    smote = SMOTE(random_state=random_state, k_neighbors=5)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    return {
        "X_train": X_train_res,
        "y_train": y_train_res,
        "X_test": X_test,
        "y_test": y_test,
        "feature_cols": feature_cols,
        "scaler": scaler,
    }


if __name__ == "__main__":
    result = load_and_preprocess(Path(__file__).resolve().parents[1] / "data" / "dns_traffic.csv")
    print("Train shape (post-SMOTE):", result["X_train"].shape)
    print("Test shape:", result["X_test"].shape)
    print("\nTrain class balance post-SMOTE:")
    print(result["y_train"].value_counts())
