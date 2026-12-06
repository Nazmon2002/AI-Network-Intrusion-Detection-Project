
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = (
    ROOT / "data" / "processed" / "independent_validation"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD EVALUATION RESULTS
# ==========================================

def load_metrics(filename):

    path = RESULT_DIR / filename

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


experiment_1 = load_metrics(
    "afternoon_to_morning_metrics.json"
)

experiment_2 = load_metrics(
    "morning_to_afternoon_metrics.json"
)


# ==========================================
# 3. PERFORMANCE COMPARISON
# ==========================================

labels = [
    "Random Holdout",
    "Afternoon to Morning",
    "Morning to Afternoon"
]

accuracy = [
    0.9992,
    experiment_1["accuracy"],
    experiment_2["accuracy"]
]

balanced_accuracy = [
    0.9793,
    experiment_1["balanced_accuracy"],
    experiment_2["balanced_accuracy"]
]


def create_comparison_chart(values, title, filename):

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(labels))

    bars = ax.bar(
        x,
        [v * 100 for v in values],
        width=0.55
    )

    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 110)

    ax.bar_label(
        bars,
        labels=[f"{v * 100:.2f}%" for v in values],
        padding=4
    )

    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=10)
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", filename)


# Accuracy chart
create_comparison_chart(
    accuracy,
    "Accuracy Comparison",
    "accuracy_comparison.png"
)


# Balanced accuracy chart
create_comparison_chart(
    balanced_accuracy,
    "Balanced Accuracy Comparison",
    "balanced_accuracy_comparison.png"
)


# ==========================================
# 4. UNSEEN ATTACK DETECTION RATE
# ==========================================

attack_names = ["Bot", "DDoS"]

detection_rates = [0, 0]

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    attack_names,
    detection_rates,
    width=0.45
)

ax.set_title(
    "Unseen Attack Detection Rate",
    fontsize=15,
    fontweight="bold"
)

ax.set_ylabel("Detection Rate (%)")
ax.set_ylim(0, 110)

ax.bar_label(
    bars,
    labels=["0.00%", "0.00%"],
    padding=4
)

ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "unseen_attack_detection.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved: unseen_attack_detection.png")


# ==========================================
# 5. CONFUSION MATRIX VISUALIZATION
# ==========================================

def create_confusion_matrix(data, filename, title):

    matrix = np.array(data["confusion_matrix"])

    class_names = data["confusion_matrix_labels"]

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(
        matrix,
        interpolation="nearest"
    )

    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))

    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    plt.setp(
        ax.get_xticklabels(),
        rotation=20,
        ha="right"
    )

    for i in range(matrix.shape[0]):

        for j in range(matrix.shape[1]):

            ax.text(
                j,
                i,
                f"{matrix[i, j]:,}",
                ha="center",
                va="center"
            )

    fig.colorbar(image, ax=ax)

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", filename)


create_confusion_matrix(
    experiment_1,
    "confusion_matrix_afternoon_to_morning.png",
    "Afternoon to Morning Confusion Matrix"
)

create_confusion_matrix(
    experiment_2,
    "confusion_matrix_morning_to_afternoon.png",
    "Morning to Afternoon Confusion Matrix"
)


# ==========================================
# 6. COMPLETION
# ==========================================

print("\n" + "=" * 50)
print("ALL VISUALIZATIONS CREATED SUCCESSFULLY!")
print("=" * 50)

print("\nOutput folder:")
print(RESULT_DIR)
