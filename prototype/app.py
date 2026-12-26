"""
FastAPI prototype: real-time DNS threat classification scoring service.

Run with:
    uvicorn app:app --reload --port 8000

Then POST a JSON payload to /predict, e.g.:
    curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
        "packet_length": 64, "domain_entropy": 3.1, "query_rate_per_sec": 120.0,
        "ttl": 60, "subdomain_count": 1, "nxdomain_ratio": 0.3,
        "session_duration_sec": 5.0, "anomaly_score": 0.8,
        "protocol": "UDP", "traffic_type": "DNS", "device_type": "IoT"
    }'
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, Field

RESULTS_DIR = Path(__file__).parent.parent / "results"

app = FastAPI(
    title="DNS Threat Classification API",
    description="Real-time scoring service using a stacked ensemble (RF + XGBoost + LightGBM -> LR).",
    version="1.0.0",
)

model = joblib.load(RESULTS_DIR / "stacked_model.joblib")
label_encoder = joblib.load(RESULTS_DIR / "label_encoder.joblib")
scaler = joblib.load(RESULTS_DIR / "scaler.joblib")
with open(RESULTS_DIR / "feature_cols.json") as f:
    FEATURE_COLS = json.load(f)

NUMERIC_FEATURES = [
    "packet_length", "domain_entropy", "query_rate_per_sec", "ttl",
    "subdomain_count", "nxdomain_ratio", "session_duration_sec", "anomaly_score",
]


class DNSRecord(BaseModel):
    packet_length: float = Field(..., description="Packet length in bytes")
    domain_entropy: float = Field(..., description="Shannon entropy of queried domain")
    query_rate_per_sec: float = Field(..., description="Queries per second from source")
    ttl: float = Field(..., description="Time-to-live value")
    subdomain_count: int = Field(..., description="Number of subdomains in query")
    nxdomain_ratio: float = Field(..., description="Ratio of NXDOMAIN responses")
    session_duration_sec: float = Field(..., description="Session duration in seconds")
    anomaly_score: float = Field(..., description="Upstream heuristic anomaly score (0-1)")
    protocol: str = Field(..., description="TCP, UDP, or ICMP")
    traffic_type: str = Field(..., description="DNS, HTTP, or FTP")
    device_type: str = Field(..., description="Workstation, Server, Mobile, or IoT")


@app.get("/")
def root():
    return {
        "service": "DNS Threat Classification API",
        "classes": list(label_encoder.classes_),
        "docs": "/docs",
    }


@app.post("/predict")
def predict(record: DNSRecord):
    row = record.model_dump()
    df = pd.DataFrame([row])

    # One-hot encode to match training feature space
    df_encoded = pd.get_dummies(df, columns=["protocol", "traffic_type", "device_type"])

    # Align columns with training feature set (fill missing dummy columns with 0)
    for col in FEATURE_COLS:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    df_encoded = df_encoded[FEATURE_COLS]

    # Scale numeric features with the fitted scaler
    df_encoded[NUMERIC_FEATURES] = scaler.transform(df_encoded[NUMERIC_FEATURES])

    pred_idx = model.predict(df_encoded)[0]
    proba = model.predict_proba(df_encoded)[0]
    pred_label = label_encoder.inverse_transform([pred_idx])[0]

    return {
        "predicted_class": pred_label,
        "class_probabilities": {
            cls: round(float(p), 4) for cls, p in zip(label_encoder.classes_, proba)
        },
    }


@app.get("/health")
def health():
    return {"status": "ok"}
