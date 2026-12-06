
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    roc_auc_score,
)

# Load dataset and saved model
df = pd.read_csv("data/processed/ids_cleaned.csv")
artifact = joblib.load("models/random_forest_ids.joblib")

model = artifact["model"]
features = artifact["feature_names"]

X = df[features].apply(pd.to_numeric, errors="coerce")
X = X.replace([float("inf"), float("-inf")], float("nan"))
X = X.fillna(X.median())
y = df["Label"]

# Recreate the same test split
_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Predict
y_pred = model.predict(X_test)
y_score = model.predict_proba(X_test)[:, 1]

# Print evaluation report
print("--- CLASSIFICATION REPORT ---")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal (BENIGN)", "Attack (DDoS)"],
    digits=4,
))

print("ROC-AUC:", round(roc_auc_score(y_test, y_score), 4))

# Plot confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Normal", "DDoS"],
    cmap="Blues",
)
plt.title("Random Forest - Confusion Matrix")
plt.tight_layout()
plt.savefig("data/processed/confusion_matrix.png")
plt.close()

# Plot ROC curve
RocCurveDisplay.from_predictions(y_test, y_score)
plt.title("Random Forest - ROC Curve")
plt.tight_layout()
plt.savefig("data/processed/roc_curve.png")
plt.close()

print("\nEvaluation charts saved successfully!")
