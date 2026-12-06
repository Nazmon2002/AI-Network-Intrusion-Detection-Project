
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

MODEL_PATH = "models/random_forest_multiclass.joblib"
OUTPUT_DIR = "data/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading trained multiclass model...")

artifact = joblib.load(MODEL_PATH)

model = artifact["pipeline"]
feature_names = artifact["feature_names"]

# Extract Random Forest from the trained pipeline
rf = model.named_steps["model"]

# Calculate feature importance
importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

# Save all feature importances
csv_path = os.path.join(
    OUTPUT_DIR,
    "feature_importance.csv"
)

importance.to_csv(csv_path, index=False)

# Display top 20 features
top20 = importance.head(20)

print("\nTop 20 Important Features:")
print(top20.to_string(index=False))

# Create visualization
plt.figure(figsize=(12, 8))

plt.barh(
    top20["Feature"][::-1],
    top20["Importance"][::-1]
)

plt.xlabel("Feature Importance")
plt.ylabel("Network Feature")
plt.title("Top 20 Features - Random Forest IDS")
plt.tight_layout()

plot_path = os.path.join(
    OUTPUT_DIR,
    "feature_importance_top20.png"
)

plt.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close()

print("\nFeature importance CSV saved:", csv_path)
print("Feature importance chart saved:", plot_path)
print("\nFeature importance analysis completed successfully!")
