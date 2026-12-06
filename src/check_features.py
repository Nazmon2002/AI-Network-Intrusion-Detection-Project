
import pandas as pd
from pathlib import Path

files = [
    "data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "data/raw/Friday-WorkingHours-Morning.pcap_ISCX.csv",
]

dataframes = []

for file in files:
    print(f"\nChecking: {Path(file).name}")

    df = pd.read_csv(file, nrows=5, low_memory=False)
    df.columns = df.columns.str.strip()

    dataframes.append(df)

columns_1 = set(dataframes[0].columns)
columns_2 = set(dataframes[1].columns)

print("\nColumns in first CSV:", len(columns_1))
print("Columns in second CSV:", len(columns_2))

print("\nColumns missing from second CSV:")
print(sorted(columns_1 - columns_2))

print("\nColumns missing from first CSV:")
print(sorted(columns_2 - columns_1))

if columns_1 == columns_2:
    print("\nSUCCESS: Both CSVs have the same column names!")
else:
    print("\nWARNING: Column names do not match.")
