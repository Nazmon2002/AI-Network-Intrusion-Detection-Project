
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"

OUTPUT_DIR = (
    ROOT / "data" / "processed" / "independent_validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AFTERNOON_FILE = (
    RAW_DIR / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
)

MORNING_FILE = (
    RAW_DIR / "Friday-WorkingHours-Morning.pcap_ISCX.csv"
)


# ==========================================
# 2. LOAD AND PREPROCESS DATASET
# ==========================================

def load_dataset(path):

    df = pd.read_csv(
        path,
        low_memory=False,
        encoding="utf-8-sig"
    )

    # Clean column names
    df.columns = df.columns.str.strip()

    # Clean labels
    df["Label"] = df["Label"].astype(str).str.strip()

    # Separate features and labels
    X = df.drop(columns=["Label"])

    y = df["Label"]

    # Convert features to numeric
    X = X.apply(pd.to_numeric, errors="coerce")

    # Replace infinite values with NaN
    X = X.replace([np.inf, -np.inf], np.nan)

    return X, y


# ==========================================
# 3. RUN INDEPENDENT SESSION VALIDATION
# ==========================================

def run_validation(
    train_name,
    X_train,
    y_train,
    test_name,
    X_test,
    y_test
):

    print("\n" + "=" * 65)
    print(f"TRAIN: {train_name} | TEST: {test_name}")
    print("=" * 65)

    # Select features that vary in training data only
    varying_columns = X_train.nunique(dropna=True)

    feature_names = varying_columns[
        varying_columns > 1
    ].index.tolist()

    X_train = X_train[feature_names]
    X_test = X_test[feature_names]

    # ======================================
    # BUILD MACHINE LEARNING PIPELINE
    # ======================================

    pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "model",
            RandomForestClassifier(
                n_estimators=150,
                random_state=42,
                n_jobs=-1,
                class_weight="balanced_subsample"
            )
        )

    ])

    # Train using source session only
    pipeline.fit(X_train, y_train)

    # Predict target session
    predictions = pipeline.predict(X_test)

    trained_classes = pipeline.named_steps[
        "model"
    ].classes_

    # ======================================
    # EVALUATION METRICS
    # ======================================

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    # Include every actual and predicted class
    all_classes = sorted(
        set(y_test.astype(str))
        | set(pd.Series(predictions).astype(str))
    )

    # Complete classification report
    report = classification_report(
        y_test,
        predictions,
        labels=all_classes,
        output_dict=True,
        zero_division=0
    )

    # Complete confusion matrix
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=all_classes
    )

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print("\nTraining rows:", len(X_train))
    print("Testing rows:", len(X_test))

    print("Features used:", len(feature_names))

    print("Training classes:", list(trained_classes))

    print("Testing classes:", sorted(y_test.unique()))

    print("Evaluation classes:", all_classes)

    print(f"\nAccuracy: {accuracy:.4f}")

    print(
        f"Balanced accuracy: {balanced_accuracy:.4f}"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=all_classes,
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print("Class order:", all_classes)

    print(matrix)

    # ======================================
    # UNSEEN ATTACK DETECTION ANALYSIS
    # ======================================

    unseen_classes = sorted(
        set(y_test.unique()) - set(trained_classes)
    )

    for attack in unseen_classes:

        attack_samples = (
            y_test == attack
        )

        total_attacks = int(
            attack_samples.sum()
        )

        detected_attacks = int(
            (
                predictions[attack_samples.to_numpy()]
                != "BENIGN"
            ).sum()
        )

        detection_rate = (
            detected_attacks / total_attacks * 100
            if total_attacks > 0
            else 0
        )

        print(f"\nUnseen attack: {attack}")

        print("Actual attack samples:", total_attacks)

        print(
            "Detected as attack:",
            detected_attacks
        )

        print(
            f"Unseen attack detection rate: {detection_rate:.2f}%"
        )

    # ======================================
    # SAVE RESULTS
    # ======================================

    experiment_name = (
        f"{train_name.lower()}_to_{test_name.lower()}"
    )

    result = {

        "training_session": train_name,

        "testing_session": test_name,

        "training_rows": int(len(X_train)),

        "testing_rows": int(len(X_test)),

        "features_used": int(len(feature_names)),

        "training_classes": list(
            map(str, trained_classes)
        ),

        "testing_classes": sorted(
            map(str, y_test.unique())
        ),

        "evaluation_classes": all_classes,

        "accuracy": float(accuracy),

        "balanced_accuracy": float(
            balanced_accuracy
        ),

        "classification_report": report,

        "confusion_matrix": matrix.tolist(),

        "confusion_matrix_labels": all_classes

    }

    # Save metrics JSON
    metrics_path = (
        OUTPUT_DIR / f"{experiment_name}_metrics.json"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    # Save predictions CSV
    predictions_path = (
        OUTPUT_DIR / f"{experiment_name}_predictions.csv"
    )

    pd.DataFrame({

        "actual_label": y_test.to_numpy(),

        "predicted_label": predictions

    }).to_csv(
        predictions_path,
        index=False
    )

    print("\nResults saved:")
    print(metrics_path)
    print(predictions_path)


# ==========================================
# 4. MAIN FUNCTION
# ==========================================

def main():

    print(
        "Loading original CIC-IDS2017 datasets..."
    )

    X_afternoon, y_afternoon = load_dataset(
        AFTERNOON_FILE
    )

    X_morning, y_morning = load_dataset(
        MORNING_FILE
    )

    print(
        "\nAfternoon:",
        X_afternoon.shape,
        y_afternoon.value_counts().to_dict()
    )

    print(
        "\nMorning:",
        X_morning.shape,
        y_morning.value_counts().to_dict()
    )

    # ======================================
    # EXPERIMENT 1
    # Afternoon -> Morning
    # BENIGN + DDoS -> BENIGN + Bot
    # ======================================

    run_validation(

        "Afternoon",

        X_afternoon,

        y_afternoon,

        "Morning",

        X_morning,

        y_morning

    )

    # ======================================
    # EXPERIMENT 2
    # Morning -> Afternoon
    # BENIGN + Bot -> BENIGN + DDoS
    # ======================================

    run_validation(

        "Morning",

        X_morning,

        y_morning,

        "Afternoon",

        X_afternoon,

        y_afternoon

    )

    print(
        "\nIndependent session validation completed!"
    )

    print(
        "Results folder:",
        OUTPUT_DIR
    )


# ==========================================
# 5. EXECUTION
# ==========================================

if __name__ == "__main__":

    main()
