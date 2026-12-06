
import pandas as pd
from pathlib import Path

files = [
    "data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "data/raw/Friday-WorkingHours-Morning.pcap_ISCX.csv",
]

for file in files:
    print(f"\nFILE: {Path(file).name}")

    df = pd.read_csv(file, low_memory=False)
    df.columns = df.columns.str.strip()
    df["Label"] = df["Label"].astype(str).str.strip()

    print("Shape:", df.shape)
    print("Labels:")
    print(df["Label"].value_counts().to_string())

    print("\nFeature count (excluding Label):",
          len(df.columns) - 1)
