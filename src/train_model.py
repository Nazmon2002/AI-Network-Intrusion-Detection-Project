
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# 1. Load cleaned dataset
df = pd.read_csv("data/processed/ids_cleaned.csv")

# 2. Separate features and target
X = df.drop(columns=["Label"])
y = df["Label"]

# 3. Convert features to numeric values
X = X.apply(pd.to_numeric, errors="coerce")

# Replace infinity with missing values
X = X.replace([float("inf"), float("-inf")], float("nan"))

# Remove constant features
constant_cols = X.columns[X.nunique(dropna=False) <= 1].tolist()
X = X.drop(columns=constant_cols)

print("Constant features removed:", len(constant_cols))
print("Removed columns:", constant_cols)

# Fill missing values using median
X = X.fillna(X.median())

print("\nDataset shape after removing constants:", X.shape)
print("\nTarget distribution:")
print(y.value_counts())

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 5. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
)

# 6. Train model
print("\nTraining model...")
model.fit(X_train, y_train)
print("Training completed!")

# 7. Predict
y_pred = model.predict(X_test)

# 8. Evaluate model
print("\n--- MODEL EVALUATION ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Normal (BENIGN)", "Attack (DDoS)"],
        digits=4,
        zero_division=0,
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

# 9. Feature importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns,
).sort_values(ascending=False)

print("\nTop 10 Important Features:")
print(importance.head(10))

# 10. Save model and feature names
Path("models").mkdir(parents=True, exist_ok=True)

model_artifact = {
    "model": model,
    "feature_names": X.columns.tolist(),
    "constant_columns": constant_cols,
}

joblib.dump(
    model_artifact,
    "models/random_forest_ids.joblib",
)

print("\nModel saved successfully!")
print("Location: models/random_forest_ids.joblib")
