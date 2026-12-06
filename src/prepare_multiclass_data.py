
import pandas as pd
from pathlib import Path

files = [
    "data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "data/raw/Friday-WorkingHours-Morning.pcap_ISCX.csv",
]

output_path = Path("data/processed/ids_multiclass.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

frames = []

for file in files:
    print("Loading:", Path(file).name)
    df = pd.read_csv(file, low_memory=False)
    df.columns = df.columns.str.strip()
    df["Label"] = df["Label"].astype(str).str.strip()
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

# Keep the three target classes
data = data[data["Label"].isin(["BENIGN", "DDoS", "Bot"])].copy()

feature_cols = [c for c in data.columns if c != "Label"]

# Convert features to numeric and normalize infinite values
data[feature_cols] = data[feature_cols].apply(
    pd.to_numeric, errors="coerce"
)
data[feature_cols] = data[feature_cols].replace(
    [float("inf"), float("-inf")],
    float("nan")
)

# Find feature groups associated with more than one label
label_counts = data.groupby(
    feature_cols, dropna=False
)["Label"].transform("nunique")

conflict_mask = label_counts > 1
print("Conflicting rows removed:", int(conflict_mask.sum()))

data = data.loc[~conflict_mask].copy()

# Remove rows with no usable feature values at all
data = data.dropna(subset=feature_cols, how="all")

data.to_csv(output_path, index=False)

print("\nFinal dataset shape:", data.shape)
print("\nClass distribution:")
print(data["Label"].value_counts().to_string())
print("\nRemaining missing feature values:",
      int(data[feature_cols].isna().sum().sum()))
print("\nSaved to:", output_path)
