import pandas as pd
from pathlib import Path

# Change this to your actual second CSV filename
file_path = Path(
    "data/raw/Friday-WorkingHours-Morning.pcap_ISCX.csv"
)

df = pd.read_csv(file_path, low_memory=False)

# Clean column names and labels
df.columns = df.columns.str.strip()

if "Label" not in df.columns:
    raise ValueError(
        "Label column not found. Check the CSV file."
    )

df["Label"] = df["Label"].astype(str).str.strip()

print("Dataset shape:", df.shape)

print("\nLabels:")
print(df["Label"].value_counts().head(20))

print("\nFirst 15 column names:")
print(df.columns[:15].tolist())

print("\nMissing labels:", df["Label"].isna().sum())
