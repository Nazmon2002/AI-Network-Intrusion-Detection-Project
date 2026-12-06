import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# 1. Load saved model
artifact = joblib.load("models/random_forest_ids.joblib")
model = artifact["model"]
feature_names = artifact["feature_names"]

# 2. Load external dataset
file_path = (
    "data/raw/Friday-WorkingHours-Morning.pcap_ISCX.csv"
)
df = pd.read_csv(file_path, low_memory=False)

df.columns = df.columns.str.strip()
df["Label"] = df["Label"].astype(str).str.strip()

# 3. Keep only labels we can evaluate
df = df[df["Label"].isin(["BENIGN", "Bot"])].copy()

# 4. Map labels
y = df["Label"].map({"BENIGN": 0, "Bot": 1})

# 5. Prepare exactly the features used by the model
missing = [col for col in feature_names if col not in df.columns]

if missing:
    raise ValueError(f"Missing model features: {missing}")

X = df[feature_names].apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

# Use training data medians saved separately if available.
# For now, fill invalid external values with zero.
X = X.fillna(0)

# 6. Predict with the saved model (no retraining)
print("External dataset shape:", X.shape)
print("External label distribution:")
print(y.value_counts())

print("\nPredicting...")
y_pred = model.predict(X)

# 7. Evaluate
print("\n--- EXTERNAL VALIDATION ---")
print(f"Accuracy: {accuracy_score(y, y_pred):.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y,
        y_pred,
        labels=[0, 1],
        target_names=["Normal (BENIGN)", "Attack (Bot)"],
        digits=4,
        zero_division=0,
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y, y_pred, labels=[0, 1]))




# 8. Analyze predicted classes and attack probabilities
print("\n--- PREDICTION ANALYSIS ---")

print("\nPredicted class counts:")
print(pd.Series(y_pred).value_counts().sort_index())

if hasattr(model, "predict_proba"):
    probabilities = model.predict_proba(X)
    attack_index = list(model.classes_).index(1)
    attack_scores = probabilities[:, attack_index]

    result = pd.DataFrame({
        "Actual_Label": y.to_numpy(),
        "Predicted_Label": y_pred,
        "Attack_Score": attack_scores,
    })

    print("\nMean attack score by actual label:")
    print(result.groupby("Actual_Label")["Attack_Score"].mean())

    print("\nAttack score percentiles for Bot traffic:")
    print(
        result.loc[result["Actual_Label"] == 1, "Attack_Score"]
        .quantile([0, 0.25, 0.5, 0.75, 0.9, 0.99, 1])
    )





from sklearn.metrics import precision_score, recall_score, f1_score

# Evaluate different thresholds on external data
if hasattr(model, "predict_proba"):
    print("\n--- THRESHOLD ANALYSIS ---")

    thresholds = [0.5, 0.2, 0.1, 0.05, 0.01, 0.001]

    for threshold in thresholds:
        threshold_pred = (attack_scores >= threshold).astype(int)

        precision = precision_score(
            y, threshold_pred, zero_division=0
        )
        recall = recall_score(
            y, threshold_pred, zero_division=0
        )
        f1 = f1_score(
            y, threshold_pred, zero_division=0
        )

        false_positives = (
            ((y.to_numpy() == 0) & (threshold_pred == 1)).sum()
        )

        true_positives = (
            ((y.to_numpy() == 1) & (threshold_pred == 1)).sum()
        )

        print(
            f"Threshold={threshold:.3f} | "
            f"Bot detected={true_positives}/{(y == 1).sum()} | "
            f"False alarms={false_positives} | "
            f"Precision={precision:.4f} | "
            f"Recall={recall:.4f} | "
            f"F1={f1:.4f}"
        )

