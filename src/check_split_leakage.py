import pandas as pd
from sklearn.model_selection import train_test_split

path = "data/processed/ids_multiclass.csv"

df = pd.read_csv(path, low_memory=False)
df.columns = df.columns.str.strip()

X = df.drop(columns=["Label"])
y = df["Label"].astype(str).str.strip()

# Match the same split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Use non-constant features, as in the training script
constant_cols = X_train.columns[
    X_train.nunique(dropna=False) <= 1
].tolist()

X_train = X_train.drop(columns=constant_cols)
X_test = X_test.drop(columns=constant_cols)

# Count test rows whose feature combination exists in training
train_features = pd.MultiIndex.from_frame(X_train)
test_features = pd.MultiIndex.from_frame(X_test)

overlap_mask = test_features.isin(train_features)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Test rows with feature combinations seen in training:",
      int(overlap_mask.sum()))
print("Overlap percentage:",
      round(overlap_mask.mean() * 100, 3), "%")

print("\nTest rows by label:")
print(y_test.value_counts().to_string())

print("\nOverlapping test rows by label:")
print(y_test.iloc[overlap_mask].value_counts().to_string())
