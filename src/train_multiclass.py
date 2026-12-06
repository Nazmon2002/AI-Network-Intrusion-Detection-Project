
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
)

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

data_path = Path("data/processed/ids_multiclass.csv")
model_path = Path("models/random_forest_multiclass.joblib")
output_dir = Path("data/processed")

model_path.parent.mkdir(parents=True, exist_ok=True)
output_dir.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(data_path, low_memory=False)
df.columns = df.columns.str.strip()

X = df.drop(columns=["Label"])
y = df["Label"].astype(str).str.strip()

X = X.apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

print("Dataset shape:", df.shape)
print("Class distribution:")
print(y.value_counts().to_string())

# --------------------------------------------------
# 3. Split dataset
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# Remove constant features based on training data only
constant_cols = X_train.columns[
    X_train.nunique(dropna=False) <= 1
].tolist()

X_train = X_train.drop(columns=constant_cols)
X_test = X_test.drop(columns=constant_cols)

feature_names = X_train.columns.tolist()

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Features used:", len(feature_names))
print("Constant features removed:", len(constant_cols))

# --------------------------------------------------
# 4. Build and train pipeline
# --------------------------------------------------

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )),
])

print("\nTraining Random Forest model...")

pipeline.fit(X_train, y_train)

# --------------------------------------------------
# 5. Evaluate on held-out test set
# --------------------------------------------------

print("\nEvaluating model...")

y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)

classes = pipeline.named_steps["model"].classes_.tolist()

accuracy = accuracy_score(y_test, y_pred)
balanced_accuracy = balanced_accuracy_score(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred,
    labels=classes,
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(report).transpose()

report_path = output_dir / "classification_report_multiclass.csv"
report_df.to_csv(report_path)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=classes,
)

print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(
    y_test,
    y_pred,
    labels=classes,
    digits=4,
    zero_division=0,
))

print("Accuracy:", round(accuracy, 4))
print("Balanced accuracy:", round(balanced_accuracy, 4))

print("\nConfusion matrix:")
print("Labels:", classes)
print(cm)

# --------------------------------------------------
# 6. Save test predictions and probabilities
# --------------------------------------------------

predictions_df = pd.DataFrame({
    "actual_label": y_test.to_numpy(),
    "predicted_label": y_pred,
})

for i, class_name in enumerate(classes):
    predictions_df[f"probability_{class_name}"] = y_proba[:, i]

predictions_path = output_dir / "test_predictions.csv"
predictions_df.to_csv(predictions_path, index=False)

# --------------------------------------------------
# 7. Save evaluation metrics
# --------------------------------------------------

metrics = {
    "evaluation_type": "Stratified random holdout test",
    "test_size": 0.20,
    "random_state": 42,
    "training_rows": int(len(X_train)),
    "testing_rows": int(len(X_test)),
    "feature_count": int(len(feature_names)),
    "classes": classes,
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced_accuracy),
    "class_distribution_test": {
        str(k): int(v)
        for k, v in y_test.value_counts().items()
    },
}

metrics_path = output_dir / "evaluation_metrics.json"

with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=4)

# --------------------------------------------------
# 8. Save confusion matrix chart
# --------------------------------------------------

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes,
)

disp.plot(cmap="Blues", xticks_rotation=30)

plt.title("Random Forest - Multiclass Confusion Matrix")
plt.tight_layout()

cm_path = output_dir / "confusion_matrix_multiclass.png"
plt.savefig(cm_path, dpi=150)
plt.close()

# --------------------------------------------------
# 9. Save model artifact
# --------------------------------------------------

artifact = {
    "pipeline": pipeline,
    "feature_names": feature_names,
    "constant_columns": constant_cols,
    "classes": classes,
}

joblib.dump(artifact, model_path)

# --------------------------------------------------
# 10. Completion summary
# --------------------------------------------------

print("\n========== TRAINING COMPLETED ==========")
print("Model:", model_path)
print("Classification report:", report_path)
print("Test predictions:", predictions_path)
print("Evaluation metrics:", metrics_path)
print("Confusion matrix:", cm_path)

print("\nAll files saved successfully!")
print("Evaluation uses held-out test data.")
print("Note: This is a random split, not an unseen-session test.")
