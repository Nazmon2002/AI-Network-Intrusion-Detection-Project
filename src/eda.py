
import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("data/processed/ids_cleaned.csv")

# 1. Show dataset information
print("--- DATASET INFO ---")
print("Shape:", df.shape)
print("\nLabels:")
print(df["Label"].value_counts())

# 2. Plot class distribution
label_counts = df["Label"].value_counts().sort_index()

label_names = {
    0: "Normal (BENIGN)",
    1: "Attack (DDoS)"
}

label_counts.index = [
    label_names[label] for label in label_counts.index
]

label_counts.plot(kind="bar")
plt.title("Normal vs DDoS Traffic Distribution")
plt.xlabel("Traffic Type")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("data/processed/label_distribution.png")
plt.show()

# 3. Inspect selected numeric features
features = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Flow Bytes/s"
]

print("\n--- FEATURE SUMMARY ---")
print(df[features].describe().round(2))

print("\nChart saved to data/processed/label_distribution.png")
