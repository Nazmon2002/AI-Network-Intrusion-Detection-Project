
import pandas as pd
from pathlib import Path
import numpy as np

path = Path("data/processed/ids_multiclass.csv")

df = pd.read_csv(path, low_memory=False)
df.columns = df.columns.str.strip()

print("Dataset shape:", df.shape)

print("\nLabel distribution:")
print(df["Label"].value_counts().to_string())

X = df.drop(columns=["Label"])

print("\nRows with all features missing:",
      X.isna().all(axis=1).sum())

print("Total missing feature values:", X.isna().sum().sum())

numeric = X.select_dtypes(include="number")
print("Total infinite values:",
      np.isinf(numeric.to_numpy()).sum())

print("Exact duplicate rows:", df.duplicated().sum())

print("\nConstant columns:")
constant_cols = X.columns[X.nunique(dropna=False) <= 1].tolist()
print(constant_cols)
print("Constant column count:", len(constant_cols))
