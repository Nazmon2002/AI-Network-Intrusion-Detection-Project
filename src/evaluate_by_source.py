import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report
)

files = [
    (
        "data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        "Afternoon_DDoS"
    ),
    (
        "data/raw/Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "Morning_Bot"
    ),
]

frames = []

for path, source_name in files:
    print("Loading:", source_name)

    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    df["Label"] = df["Label"].astype(str).str.strip()
    df["_source"] = source_name

    frames.append(df)

df = pd.concat(frames, ignore_index=True)

# Keep only the target classes
df = df[df["Label"].isin(["BENIGN", "DDoS", "Bot"])].copy()

feature_cols = [c for c in df.columns
                if c not in ["Label", "_source"]]

X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)
y = df["Label"]
source = df["_source"]

# Remove the two rows with identical features but conflicting labels
label_counts = X.groupby(
    [X[c] for c in X.columns],
    dropna=False
) if False else None

# Group feature rows by their complete feature combination
grouped = df.groupby(
    feature_cols, dropna=False, sort=False
)["Label"].transform("nunique")

conflict_mask = grouped > 1
print("Conflicting rows removed:", int(conflict_mask.sum()))

X = X.loc[~conflict_mask].reset_index(drop=True)
y = y.loc[~conflict_mask].reset_index(drop=True)
source = source.loc[~conflict_mask].reset_index(drop=True)

# Remove constant features
constant_cols = X.columns[
    X.nunique(dropna=False) <= 1
].tolist()
X = X.drop(columns=constant_cols)

# Reproducible random split
indices = np.arange(len(X))
train_idx, test_idx = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y
)

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample"
    ))
])

pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
pred = pipeline.predict(X.iloc[test_idx])

test_y = y.iloc[test_idx].reset_index(drop=True)
test_source = source.iloc[test_idx].reset_index(drop=True)

print("\nOverall accuracy:",
      round(accuracy_score(test_y, pred), 4))
print("Overall balanced accuracy:",
      round(balanced_accuracy_score(test_y, pred), 4))

for source_name in source.unique():
    mask = test_source == source_name

    print("\n" + "=" * 55)
    print("SOURCE:", source_name)
    print("Test rows:", int(mask.sum()))
    print("\nClass distribution:")
    print(test_y[mask].value_counts().to_string())

    print("\nClassification report:")
    print(classification_report(
        test_y[mask],
        pred[mask],
        zero_division=0
    ))
