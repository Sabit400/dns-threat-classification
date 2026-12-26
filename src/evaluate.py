"""
Evaluation script for the DNS Threat Classification stacked ensemble model.
Produces: classification report, confusion matrix plot, multi-class ROC curves,
and a metrics.json summary for the README / results section.
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
)
from sklearn.preprocessing import label_binarize

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

model = joblib.load(RESULTS_DIR / "stacked_model.joblib")
le = joblib.load(RESULTS_DIR / "label_encoder.joblib")
X_test = pd.read_csv(RESULTS_DIR / "X_test.csv")
y_test = pd.read_csv(RESULTS_DIR / "y_test.csv")["label"].values

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)
class_names = le.classes_

# --- Classification report ---
report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
print(classification_report(y_test, y_pred, target_names=class_names))

overall_metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision_weighted": precision_score(y_test, y_pred, average="weighted"),
    "recall_weighted": recall_score(y_test, y_pred, average="weighted"),
    "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
}
print("\nOverall weighted metrics:", overall_metrics)

with open(RESULTS_DIR / "metrics.json", "w") as f:
    json.dump({"per_class": report, "overall": overall_metrics}, f, indent=2)

# --- Confusion matrix plot ---
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix — Stacked Ensemble (DNS Threat Classification)")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
plt.close()
print("Saved confusion_matrix.png")

# --- Multi-class ROC curves (one-vs-rest) ---
y_test_bin = label_binarize(y_test, classes=range(len(class_names)))
plt.figure(figsize=(7, 6))
roc_auc_scores = {}
for i, cls in enumerate(class_names):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
    roc_auc = auc(fpr, tpr)
    roc_auc_scores[cls] = roc_auc
    plt.plot(fpr, tpr, label=f"{cls} (AUC = {roc_auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Random Classifier (AUC = 0.500)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Stacked Ensemble (One-vs-Rest)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "roc_curves.png", dpi=150)
plt.close()
print("Saved roc_curves.png")

with open(RESULTS_DIR / "roc_auc_scores.json", "w") as f:
    json.dump(roc_auc_scores, f, indent=2)

print("\nPer-class ROC-AUC:", roc_auc_scores)
