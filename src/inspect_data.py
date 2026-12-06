
import pandas as pd
import numpy as np

# 1. Load dataset
file_path = "data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
df = pd.read_csv(file_path)

print("Original dataset shape:", df.shape)

# 2. Clean column names
df.columns = df.columns.str.strip()

# 3. Remove leading/trailing spaces from text labels
df["Label"] = df["Label"].astype(str).str.strip()

# 4. Replace infinite values with NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# 5. Inspect missing values
print("\nMissing values:", df.isna().sum().sum())

# 6. Inspect duplicate rows
print("Duplicate rows:", df.duplicated().sum())

# 7. Remove duplicate rows
df.drop_duplicates(inplace=True)

# 8. Remove rows with missing values
df.dropna(inplace=True)

# 9. Convert labels into binary classes
df["Label"] = df["Label"].map({
    "BENIGN": 0,
    "DDoS": 1
})

# 10. Verify labels
df.dropna(subset=["Label"], inplace=True)
df["Label"] = df["Label"].astype(int)

# 11. Save cleaned dataset
output_path = "data/processed/ids_cleaned.csv"
df.to_csv(output_path, index=False)

print("\n--- CLEANING RESULTS ---")
print("Cleaned dataset shape:", df.shape)
print("\nLabel distribution:")
print(df["Label"].value_counts().rename(
    index={0: "Normal (BENIGN)", 1: "Attack (DDoS)"}
))
print("\nSaved to:", output_path)
