
import pandas as pd
from pathlib import Path

input_file = Path("data/processed/ids_multiclass.csv")
output_file = Path("data/processed/ids_test_sample.csv")

df = pd.read_csv(input_file)

# Remove rows with missing values
df = df.dropna()

# Select 30 random rows from each class
classes = ["BENIGN", "Bot", "DDoS"]
samples = []

for label in classes:
    class_data = df[df["Label"].astype(str).str.strip() == label]

    if class_data.empty:
        print(f"Warning: No rows found for {label}")
        continue

    samples.append(
        class_data.sample(
            n=min(30, len(class_data)),
            random_state=42
        )
    )

if not samples:
    raise ValueError("No valid class samples found.")

test_df = pd.concat(samples, ignore_index=True)
test_df = test_df.sample(frac=1, random_state=42).reset_index(drop=True)

output_file.parent.mkdir(parents=True, exist_ok=True)
test_df.to_csv(output_file, index=False)

print("Test CSV created successfully!")
print("Shape:", test_df.shape)
print("\nActual class distribution:")
print(test_df["Label"].value_counts())
print("\nSaved to:", output_file)
