"""
SHAP-based explainability for the DNS Threat Classification model.

Since the final model is a StackingClassifier (not a single tree model),
we explain one base learner (XGBoost) directly using TreeExplainer,
because TreeExplainer supports single tree models but not the full stack.
The plots therefore describe XGBoost, not the ensemble as a whole.
"""

import joblib
import json
import shap
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

model = joblib.load(RESULTS_DIR / "stacked_model.joblib")
le = joblib.load(RESULTS_DIR / "label_encoder.joblib")
X_test = pd.read_csv(RESULTS_DIR / "X_test.csv")

# Extract the fitted XGBoost base learner from the stacking ensemble
xgb_model = model.named_estimators_["xgb"]

# Use a sample for SHAP computation speed
sample = X_test.sample(n=1500, random_state=42)

explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(sample)

class_names = le.classes_

# shap_values shape for multiclass XGBoost: (n_samples, n_features, n_classes) in new SHAP versions
# Handle both list-of-arrays (old API) and 3D array (new API)
if isinstance(shap_values, list):
    per_class_shap = shap_values
else:
    per_class_shap = [shap_values[:, :, i] for i in range(shap_values.shape[2])]

# Global summary plot per class
for i, cls in enumerate(class_names):
    plt.figure()
    shap.summary_plot(per_class_shap[i], sample, show=False, plot_size=(8, 6))
    plt.title(f"SHAP Feature Importance — Class: {cls}")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"shap_summary_{cls}.png", dpi=150)
    plt.close()
    print(f"Saved shap_summary_{cls}.png")

# Aggregate mean |SHAP value| across all classes -> overall feature importance
import numpy as np
mean_abs_shap = np.mean([np.abs(s).mean(axis=0) for s in per_class_shap], axis=0)
feature_importance = pd.Series(mean_abs_shap, index=sample.columns).sort_values(ascending=False)

plt.figure(figsize=(8, 6))
feature_importance.head(10).plot(kind="barh")
plt.gca().invert_yaxis()
plt.xlabel("Mean |SHAP value| (average across all classes)")
plt.title("Global Feature Importance — DNS Threat Classification")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "shap_global_importance.png", dpi=150)
plt.close()
print("Saved shap_global_importance.png")

feature_importance.to_json(RESULTS_DIR / "shap_feature_importance.json")
print("\nTop features overall:")
print(feature_importance.head(10))
