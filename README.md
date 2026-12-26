# Real-Time DNS Threat Classification with Explainable Ensemble Learning

[![Tests](https://github.com/Sabit400/dns-threat-classification/actions/workflows/tests.yml/badge.svg)](https://github.com/Sabit400/dns-threat-classification/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Status:** Independent ongoing research / applied project. Not yet submitted for peer review.

**Author:** Sabit Md Asad ([sabitpe97.com](https://sabitpe97.com) · [GitHub](https://github.com/Sabit400) · [ResearchGate](https://researchgate.net/profile/Sabit-Md-Asad-2))

## Overview

This project implements a stacked ensemble machine learning pipeline for classifying
DNS network traffic into four categories: **Benign**, **DDoS**, **Malware**, and
**Intrusion**. It extends the methodological approach used in prior published research
on DNS-based cyberattack detection — SMOTE class balancing, multi-model stacked
ensembles (Random Forest, XGBoost, LightGBM with a logistic regression meta-learner) —
by adding an **explicit SHAP-based explainability layer** and a **deployable real-time
scoring API**, neither of which were part of the original published work.

This is designed as a hands-on, reproducible extension of that methodology, built to
demonstrate applied capability beyond the published paper — not a replication of it.

## Data note

The dataset used here (`data/generate_data.py`) is **synthetically generated**. Real
DNS attack datasets (e.g., CIC-DNS2021) require restricted access/credentialing that
was not available in this project's development environment. The generator produces
statistically realistic feature distributions for each traffic class (packet length,
domain entropy, query rate, TTL, subdomain count, NXDOMAIN ratio, session duration,
protocol/traffic/device metadata) based on patterns documented in DNS threat-detection
literature. This is stated plainly so results are interpreted correctly: they
demonstrate the pipeline's correctness and methodology, not real-world attack
detection performance on live network data.

## Methodology

![Methodology workflow](diagrams/methodology_workflow.svg)

1. **Data generation** — 40,000 synthetic DNS traffic records across 4 classes with
   realistic class imbalance (Benign 70%, DDoS 13.5%, Malware 10.5%, Intrusion 6%).
2. **Preprocessing** — median/mode imputation, one-hot encoding of categorical
   features, standard scaling of numeric features (fit on training data only).
3. **Class balancing** — SMOTE applied to the training split only, to avoid data
   leakage into the test set.
4. **Model training** — a `StackingClassifier` with three base learners (Random
   Forest, XGBoost, LightGBM) and a logistic regression meta-learner, trained with
   5-fold internal cross-validation for the meta-learner.
5. **Evaluation** — accuracy, precision/recall/F1 (per-class and weighted), confusion
   matrix, and one-vs-rest ROC-AUC curves.
6. **Explainability** — SHAP `TreeExplainer` applied to the XGBoost base learner,
   producing per-class summary plots and a global feature-importance ranking.
7. **Prototype serving** — a FastAPI service exposing a `/predict` endpoint for
   real-time single-record scoring, returning the predicted class and full
   probability distribution.

## Algorithms and tools

| Category | Tools / Algorithms |
|---|---|
| Base learners | Random Forest, XGBoost, LightGBM |
| Meta-learner | Logistic Regression |
| Class balancing | SMOTE (imbalanced-learn) |
| Explainability | SHAP (TreeExplainer) |
| Serving | FastAPI, Pydantic, Uvicorn |
| Core stack | Python, scikit-learn, pandas, NumPy, matplotlib, seaborn |

## Results

| Metric | Value |
|---|---|
| Overall accuracy | 99.3% |
| Weighted F1-score | 0.993 |
| Benign — Precision / Recall / F1 | 1.00 / 1.00 / 1.00 |
| DDoS — Precision / Recall / F1 | 1.00 / 1.00 / 1.00 |
| Malware — Precision / Recall / F1 | 0.98 / 0.98 / 0.98 |
| Intrusion — Precision / Recall / F1 | 0.94 / 0.94 / 0.94 |
| ROC-AUC (all classes) | 0.996 – 1.000 |

Full metrics: [`results/metrics.json`](results/metrics.json) ·
Confusion matrix: [`results/confusion_matrix.png`](results/confusion_matrix.png) ·
ROC curves: [`results/roc_curves.png`](results/roc_curves.png) ·
SHAP global importance: [`results/shap_global_importance.png`](results/shap_global_importance.png)

The top global predictors by mean absolute SHAP value were `query_rate_per_sec`,
`anomaly_score`, and `packet_length` — consistent with the domain intuition that
query-rate spikes and packet-size anomalies are the strongest DDoS/flood signals,
and that upstream heuristic anomaly scoring carries genuine independent signal
beyond the raw traffic features.

### Reproducibility

A full rerun on 2026-12-25 (Apple M5, Python 3.14) gave 99.3% accuracy and the
same top three features. Accuracy this high reflects how separable the synthetic
classes are. Do not expect it on real traffic.

## Repository structure

```
dns-threat-classification/
├── data/
│   ├── generate_data.py      # synthetic dataset generator
│   └── dns_traffic.csv       # generated dataset (40,000 rows)
├── src/
│   ├── preprocessing.py      # imputation, encoding, scaling, SMOTE
│   ├── train_models.py       # stacked ensemble training
│   ├── evaluate.py           # metrics, confusion matrix, ROC curves
│   └── explain.py            # SHAP explainability
├── diagrams/
│   └── methodology_workflow.svg
├── prototype/
│   └── app.py                # FastAPI real-time scoring service
├── results/                  # metrics and plots (the model is created by training)
├── tests/                      # pytest suite, also run on GitHub
├── requirements.txt
├── requirements-dev.txt         # adds the test tools
└── README.md
```

## Running it yourself

The trained model (about 50 MB) is not stored here. Step 2 creates it, and steps 3
to 5 need it. On macOS, LightGBM also needs `brew install libomp`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest

# 1. Generate the synthetic dataset
python data/generate_data.py

# 2. Train the stacked ensemble
python src/train_models.py

# 3. Evaluate
python src/evaluate.py

# 4. Generate SHAP explainability plots
python src/explain.py

# 5. Run the prototype API
cd prototype && uvicorn app:app --reload --port 8000
# then POST to http://localhost:8000/predict — see app.py docstring for a sample request
```

## Relationship to prior published work

This project is methodologically informed by, but independent of, prior peer-reviewed
research on DNS-based cyberattack classification using stacked ensemble learning
(SMOTE + Random Forest/XGBoost/LightGBM/CatBoost + logistic regression meta-learner).
It extends that methodology in two ways not present in the original published study:
(1) an explicit SHAP explainability layer, and (2) a deployable real-time inference
API. All code, data generation, and results in this repository are original work
produced for this project.

## License

[MIT](LICENSE)
