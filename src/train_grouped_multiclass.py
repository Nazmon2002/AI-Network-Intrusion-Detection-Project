import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score
)

df = pd.read_csv(
    "data/processed/ids_multiclass.csv",
    low_memory=False
)
df.columns = df.columns.str.strip()

X = df.drop(columns=["Label"]).apply(
    pd.to_numeric, errors="coerce"
)
X = X.replace([np.inf, -np.inf], np.nan)
y = df["Label"].astype(str).str.strip()

# Remove constant features
constant_cols = X.columns[
    X.nunique(dropna=False) <= 1
].tolist()
X = X.drop(columns=constant_cols)

# Give identical feature combinations the same group ID.
# This prevents identical feature rows from crossing splits.
groups = pd.util.hash_pandas_object(
    X, index=False
).to_numpy()

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

print("\nTraining labels:")
print(y_train.value_counts().to_string())

print("\nTesting labels:")
print(y_test.value_counts().to_string())

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample"
    ))
])

print("\nTraining grouped model...")
pipeline.fit(X_train, y_train)

pred = pipeline.predict(X_test)

print("\nAccuracy:", round(accuracy_score(y_test, pred), 4))
print("Balanced accuracy:", round(
    balanced_accuracy_score(y_test, pred), 4
))

print("\nClassification report:")
print(classification_report(y_test, pred, zero_division=0))

labels = pipeline.named_steps["model"].classes_
print("Labels:", labels)
print("\nConfusion matrix:")
print(confusion_matrix(y_test, pred, labels=labels))
