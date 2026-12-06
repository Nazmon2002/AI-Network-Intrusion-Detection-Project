
import pandas as pd

path = "data/processed/ids_multiclass.csv"

df = pd.read_csv(path, low_memory=False)
df.columns = df.columns.str.strip()

feature_cols = [c for c in df.columns if c != "Label"]

# Find identical features with different labels
group_sizes = df.groupby(
    feature_cols, dropna=False
)["Label"].transform("nunique")

conflicts = df[group_sizes > 1].copy()

print("Conflicting rows:", len(conflicts))

if not conflicts.empty:
    print("\nConflicting labels:")
    print(conflicts["Label"].to_list())

    print("\nFeature values:")
    print(conflicts[feature_cols].T.to_string())

    conflicts.to_csv(
        "data/processed/conflicting_rows.csv",
        index=False
    )

    print("\nSaved to data/processed/conflicting_rows.csv")
