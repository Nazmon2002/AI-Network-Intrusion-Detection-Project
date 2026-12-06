
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from pathlib import Path

# Paths
MODEL_PATH = "models/random_forest_multiclass.joblib"
DATA_PATH = "data/processed/ids_multiclass.csv"
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading multiclass dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)

print("Loading multiclass model...")
artifact = joblib.load(MODEL_PATH)

pipeline = artifact["pipeline"]
features = artifact["feature_names"]

# Prepare features
X = df[features].apply(pd.to_numeric, errors="coerce")
X = X.replace([float("inf"), float("-inf")], float("nan"))

# Sample data to keep SHAP computation manageable
X_sample = X.sample(
    n=min(300, len(X)),
    random_state=42
)

# Use the trained pipeline's fitted imputer
imputer = pipeline.named_steps["imputer"]
X_sample_imputed = pd.DataFrame(
    imputer.transform(X_sample),
    columns=features,
    index=X_sample.index
)

# Extract trained Random Forest
rf_model = pipeline.named_steps["model"]

print("Calculating SHAP values...")
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_sample_imputed)

# Create a separate plot for each class
classes = list(rf_model.classes_)

for class_index, class_name in enumerate(classes):
    print(f"Creating SHAP plot for {class_name}...")

    # Support common SHAP output formats
    if isinstance(shap_values, list):
        class_shap = shap_values[class_index]
    elif getattr(shap_values, "ndim", 0) == 3:
        # Newer SHAP versions: samples x features x classes
        class_shap = shap_values[:, :, class_index]
    else:
        raise ValueError(
            f"Unexpected SHAP output shape: "
            f"{getattr(shap_values, 'shape', None)}"
        )

    plt.figure(figsize=(12, 8))

    shap.summary_plot(
        class_shap,
        X_sample_imputed,
        max_display=15,
        show=False
    )

    plt.title(f"SHAP Feature Impact - {class_name}")
    plt.tight_layout()

    output_path = OUTPUT_DIR / (
        f"shap_summary_{class_name.lower()}.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print("Saved:", output_path)

print("\nMulticlass SHAP analysis completed!")
