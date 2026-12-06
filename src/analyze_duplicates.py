
import pandas as pd

path = "data/processed/ids_multiclass.csv"

df = pd.read_csv(path, low_memory=False)
df.columns = df.columns.str.strip()

# Count duplicate rows, including Label
duplicate_mask = df.duplicated(keep=False)
duplicate_rows = df[duplicate_mask]

print("Total rows:", len(df))
print("Duplicate rows including first occurrences:",
      int(duplicate_mask.sum()))
print("Repeated rows after first occurrence:",
      int(df.duplicated().sum()))

print("\nLabel distribution:")
print(df["Label"].value_counts().to_string())

print("\nLabel distribution among duplicate rows:")
print(duplicate_rows["Label"].value_counts().to_string())

# Check whether identical features have different labels
features = df.drop(columns=["Label"])
temp = features.copy()
temp["_label"] = df["Label"].values

label_counts_per_feature_group = temp.groupby(
    list(features.columns),
    dropna=False
)["_label"].nunique()

conflicting_groups = int((label_counts_per_feature_group > 1).sum())

print("\nIdentical feature groups with conflicting labels:",
      conflicting_groups)
