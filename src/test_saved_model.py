
import joblib
import pandas as pd

# Load the saved model
artifact = joblib.load("models/random_forest_ids.joblib")

model = artifact["model"]
feature_names = artifact["feature_names"]

# Load one record from the cleaned dataset
df = pd.read_csv("data/processed/ids_cleaned.csv")

X = df[feature_names]
y = df["Label"]

# Select one record
sample = X.iloc[[0]]
actual_label = int(y.iloc[0])

# Predict using the saved model
prediction = int(model.predict(sample)[0])

labels = {
    0: "Normal (BENIGN)",
    1: "Attack (DDoS)",
}

print("Saved model loaded successfully!")
print("Actual traffic:", labels[actual_label])
print("Predicted traffic:", labels[prediction])
print("Prediction correct:", actual_label == prediction)
