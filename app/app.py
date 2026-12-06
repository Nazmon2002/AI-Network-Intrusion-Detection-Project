import json
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide"
)


st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, 0.2);
    }

    [data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 700;
    }

    h1 {
        font-weight: 800;
    }

    h2, h3 {
        font-weight: 700;
    }

    div[data-testid="stFileUploader"] {
        border-radius: 12px;
    }

    .stButton > button,
    .stDownloadButton > button {
        border-radius: 8px;
        font-weight: 600;
        min-height: 42px;
    }

    hr {
        margin-top: 1.5rem;
        margin-bottom: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)



# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "models" / "random_forest_multiclass.joblib"
)

IMPORTANCE_PATH = (
    ROOT / "data" / "processed" / "feature_importance.csv"
)


# --------------------------------------------------
# APP TITLE
# --------------------------------------------------

st.title("🛡️ AI-Based Network Intrusion Detection")

st.write(
    "Upload network-flow CSV data to classify traffic as "
    "BENIGN, Bot, or DDoS."
)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error(f"Model not found: {MODEL_PATH}")
    st.stop()


try:
    artifact = load_artifact()

    pipeline = artifact["pipeline"]
    features = artifact["feature_names"]

    classes = list(
        pipeline.named_steps["model"].classes_
    )

except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Select page",
    [
        "Traffic Prediction",
        "Model Information",
        "Model Evaluation",
        "Independent Validation"
    ]
)


# ==================================================
# PAGE 1: TRAFFIC PREDICTION
# ==================================================

if page == "Traffic Prediction":

    st.subheader("Upload Traffic Data")

    st.info(
        "Upload a CSV containing the same feature columns "
        "used during model training. The Label column is optional."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            # Read uploaded dataset
            df = pd.read_csv(
                uploaded_file,
                low_memory=False
            )

            df.columns = df.columns.str.strip()

            st.write("Uploaded Dataset Preview")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            # Check required features
            missing = [
                col for col in features
                if col not in df.columns
            ]

            if missing:

                st.error(
                    f"Missing {len(missing)} required "
                    "feature columns."
                )

                st.write("Missing columns:", missing)

                st.stop()

            # Select model features
            X = df[features].copy()

            # Convert values to numeric
            X = X.apply(
                pd.to_numeric,
                errors="coerce"
            )

            # Replace infinite values
            X = X.replace(
                [float("inf"), float("-inf")],
                float("nan")
            )

            # Identify rows with no usable feature values
            invalid_rows = X.isna().all(axis=1)

            invalid_count = int(invalid_rows.sum())

            if invalid_count > 0:

                st.warning(
                    f"{invalid_count} rows contain no usable "
                    "feature values and will be excluded."
                )

            # Keep valid rows
            X_valid = X.loc[~invalid_rows].copy()

            if X_valid.empty:

                st.error(
                    "No valid rows available for prediction."
                )

                st.stop()

            # Detect intrusions
            if st.button(
                "Detect Intrusions",
                type="primary"
            ):

                with st.spinner(
                    "Analyzing network traffic..."
                ):

                    predictions = pipeline.predict(X_valid)

                    probabilities = pipeline.predict_proba(
                        X_valid
                    )

                # Create prediction results
                results = pd.DataFrame(
                    {
                        "Original Row": X_valid.index + 1,
                        "Predicted Label": predictions
                    }
                )

                # Add class probabilities
                for i, class_name in enumerate(classes):

                    results[
                        f"Probability - {class_name}"
                    ] = probabilities[:, i]

                st.success(
                    "Traffic analysis completed!"
                )

                # Prediction statistics
                total = len(results)

                counts = pd.Series(
                    predictions
                ).value_counts()

                benign_count = int(
                    counts.get("BENIGN", 0)
                )

                bot_count = int(
                    counts.get("Bot", 0)
                )

                ddos_count = int(
                    counts.get("DDoS", 0)
                )

                # Metrics
                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Total Flows",
                    f"{total:,}"
                )

                c2.metric(
                    "BENIGN",
                    f"{benign_count:,}"
                )

                c3.metric(
                    "Bot",
                    f"{bot_count:,}"
                )

                c4.metric(
                    "DDoS",
                    f"{ddos_count:,}"
                )

                # Prediction distribution
                st.subheader(
                    "Prediction Distribution"
                )

                distribution = counts.reindex(
                    classes,
                    fill_value=0
                )

                st.bar_chart(distribution)

                # Prediction results
                st.subheader(
                    "Prediction Results"
                )

                st.dataframe(
                    results,
                    use_container_width=True
                )

                # Download results
                st.download_button(
                    label="Download Predictions CSV",

                    data=results.to_csv(
                        index=False
                    ).encode("utf-8"),

                    file_name="intrusion_predictions.csv",

                    mime="text/csv"
                )

                st.caption(
                    "Probabilities are model scores, not "
                    "guaranteed real-world probabilities. "
                    "Validate results before using them "
                    "for security decisions."
                )

        except Exception as e:

            st.error(
                f"Could not process this CSV: {e}"
            )


# ==================================================
# PAGE 2: MODEL INFORMATION
# ==================================================

elif page == "Model Information":

    st.subheader("Model Information")

    st.write(
        "**Model:** Random Forest multiclass classifier"
    )

    st.write(
        "**Classes:**",
        ", ".join(map(str, classes))
    )

    st.write(
        "**Input features expected:**",
        len(features)
    )

    # ----------------------------------------------
    # FEATURE IMPORTANCE
    # ----------------------------------------------

    st.subheader("Feature Importance")

    if IMPORTANCE_PATH.exists():

        try:

            importance = pd.read_csv(
                IMPORTANCE_PATH
            )

            required_columns = [
                "Feature",
                "Importance"
            ]

            if not all(
                col in importance.columns
                for col in required_columns
            ):

                st.error(
                    "Feature importance CSV must contain "
                    "'Feature' and 'Importance' columns."
                )

            else:

                top20 = (
                    importance
                    .sort_values(
                        "Importance",
                        ascending=False
                    )
                    .head(20)
                    .sort_values("Importance")
                )

                fig, ax = plt.subplots(
                    figsize=(10, 7)
                )

                ax.barh(
                    top20["Feature"],
                    top20["Importance"]
                )

                ax.set_xlabel("Importance")

                ax.set_title(
                    "Top 20 Network Features"
                )

                fig.tight_layout()

                st.pyplot(fig)

                plt.close(fig)

        except Exception as e:

            st.error(
                f"Could not load feature importance: {e}"
            )

    else:

        st.warning(
            "Feature importance file not found. "
            "Run python src/feature_importance.py first."
        )

    # ----------------------------------------------
    # SHAP EXPLANATIONS
    # ----------------------------------------------

    st.subheader("Existing SHAP Explanations")

    for class_name in classes:

        image_path = (
            ROOT
            / "data"
            / "processed"
            / f"shap_summary_{str(class_name).lower()}.png"
        )

        if image_path.exists():

            st.write(
                f"SHAP Explanation: {class_name}"
            )

            st.image(
                str(image_path),
                use_container_width=True
            )

        else:

            st.info(
                f"SHAP chart not found for {class_name}."
            )


# ==================================================
# PAGE 3: MODEL EVALUATION
# ==================================================

elif page == "Model Evaluation":
    st.subheader("Multiclass Model Evaluation")

    evaluation_dir = ROOT / "data" / "processed"

    metrics_path = evaluation_dir / "evaluation_metrics.json"
    report_path = evaluation_dir / "classification_report_multiclass.csv"
    matrix_path = evaluation_dir / "confusion_matrix_multiclass.png"
    predictions_path = evaluation_dir / "test_predictions.csv"

    if not metrics_path.exists() or not report_path.exists():
        st.error("Evaluation files not found. Train the model first.")
        st.stop()

    with open(metrics_path, "r") as file:
        metrics = json.load(file)

    report = pd.read_csv(report_path, index_col=0)

    # Overall metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "Balanced Accuracy",
        f"{metrics['balanced_accuracy'] * 100:.2f}%"
    )

    col3.metric(
        "Test Samples",
        f"{metrics['testing_rows']:,}"
    )

    col4.metric(
        "Features",
        metrics["feature_count"]
    )

    st.divider()

    # Class-wise performance
    st.subheader("Class-wise Performance")

    class_report = report.loc[
        [c for c in metrics["classes"] if c in report.index],
        ["precision", "recall", "f1-score", "support"]
    ].copy()

    st.dataframe(
        class_report.style.format({
            "precision": "{:.4f}",
            "recall": "{:.4f}",
            "f1-score": "{:.4f}",
        }),
        use_container_width=True
    )

    # Confusion matrix
    st.subheader("Confusion Matrix")

    if matrix_path.exists():
        st.image(
            str(matrix_path),
            use_container_width=True
        )
    else:
        st.warning("Confusion matrix image not found.")

    # Evaluation information
    st.subheader("Evaluation Details")

    st.write("Evaluation type:", metrics["evaluation_type"])
    st.write("Training samples:", f"{metrics['training_rows']:,}")
    st.write("Testing samples:", f"{metrics['testing_rows']:,}")
    st.write("Random state:", metrics["random_state"])
    st.write("Classes:", ", ".join(metrics["classes"]))

    st.info(
        "This evaluation uses a stratified random holdout split "
        "(80% training, 20% testing). It does not establish "
        "generalization to an unseen collection session."
    )

    # Downloads
    st.subheader("Download Evaluation Results")

    with open(report_path, "rb") as file:
        st.download_button(
            "Download Classification Report",
            data=file,
            file_name="classification_report_multiclass.csv",
            mime="text/csv"
        )

    

    if predictions_path.exists():
        with open(predictions_path, "rb") as file:
            st.download_button(
                "Download Test Predictions",
                data=file.read(),
                file_name="test_predictions.csv",
                mime="text/csv"
            )

            
    
    # Interactive class-wise performance chart
    st.subheader("Class-wise Performance Comparison")

    selected_metrics = st.multiselect(
        "Select metrics to compare",
        ["precision", "recall", "f1-score"],
        default=["precision", "recall", "f1-score"]
    )

    if selected_metrics:
        fig, ax = plt.subplots(figsize=(10, 5))

        x = np.arange(len(class_report))
        width = 0.8 / len(selected_metrics)

        for i, metric in enumerate(selected_metrics):
            positions = x - 0.4 + width / 2 + i * width

            ax.bar(
                positions,
                class_report[metric],
                width,
                label=metric
            )

        ax.set_xlabel("Traffic Class")
        ax.set_ylabel("Score")
        ax.set_title("Class-wise Performance Comparison")
        ax.set_xticks(x)
        ax.set_xticklabels(class_report.index)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info("Please select at least one metric.")



elif page == "Independent Validation":

    st.title("🔬 Independent Session Validation")

    st.write(
        "Evaluate the model's generalization capability "
        "across different CIC-IDS2017 traffic sessions."
    )

    VALIDATION_DIR = (
        ROOT / "data" / "processed" / "independent_validation"
    )

    # ======================================
    # LOAD EXPERIMENT METRICS
    # ======================================

    experiment_1_path = (
        VALIDATION_DIR / "afternoon_to_morning_metrics.json"
    )

    experiment_2_path = (
        VALIDATION_DIR / "morning_to_afternoon_metrics.json"
    )

    if not experiment_1_path.exists() or not experiment_2_path.exists():

        st.error("Independent validation results not found.")

    else:

        with open(experiment_1_path, "r", encoding="utf-8") as file:
            exp1 = json.load(file)

        with open(experiment_2_path, "r", encoding="utf-8") as file:
            exp2 = json.load(file)

        # ==================================
        # EXPERIMENT 1
        # ==================================

        st.header("Experiment 1: Afternoon → Morning")

        st.write(
            "**Training:** BENIGN + DDoS  |  "
            "**Testing:** BENIGN + Bot"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Accuracy",
            f"{exp1['accuracy'] * 100:.2f}%"
        )

        col2.metric(
            "Balanced Accuracy",
            f"{exp1['balanced_accuracy'] * 100:.2f}%"
        )

        col3.metric(
            "Unseen Bot Detection",
            "0.00%"
        )

        st.subheader("Confusion Matrix")

        cm1_path = (
            VALIDATION_DIR /
            "confusion_matrix_afternoon_to_morning.png"
        )

        if cm1_path.exists():
            st.image(
                str(cm1_path),
                caption="Afternoon to Morning Confusion Matrix",
                use_container_width=True
            )

        st.subheader("Classification Report")

        report1 = pd.DataFrame(
            exp1["classification_report"]
        ).T

        st.dataframe(
            report1.style.format("{:.4f}"),
            use_container_width=True
        )

        st.divider()

        # ==================================
        # EXPERIMENT 2
        # ==================================

        st.header("Experiment 2: Morning → Afternoon")

        st.write(
            "**Training:** BENIGN + Bot  |  "
            "**Testing:** BENIGN + DDoS"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Accuracy",
            f"{exp2['accuracy'] * 100:.2f}%"
        )

        col2.metric(
            "Balanced Accuracy",
            f"{exp2['balanced_accuracy'] * 100:.2f}%"
        )

        col3.metric(
            "Unseen DDoS Detection",
            "0.00%"
        )

        st.subheader("Confusion Matrix")

        cm2_path = (
            VALIDATION_DIR /
            "confusion_matrix_morning_to_afternoon.png"
        )

        if cm2_path.exists():
            st.image(
                str(cm2_path),
                caption="Morning to Afternoon Confusion Matrix",
                use_container_width=True
            )

        st.subheader("Classification Report")

        report2 = pd.DataFrame(
            exp2["classification_report"]
        ).T

        st.dataframe(
            report2.style.format("{:.4f}"),
            use_container_width=True
        )

        st.divider()

        # ==================================
        # PERFORMANCE VISUALIZATIONS
        # ==================================

        st.header("Performance Comparison")

        accuracy_chart = (
            VALIDATION_DIR / "accuracy_comparison.png"
        )

        balanced_chart = (
            VALIDATION_DIR / "balanced_accuracy_comparison.png"
        )

        detection_chart = (
            VALIDATION_DIR / "unseen_attack_detection.png"
        )

        if accuracy_chart.exists():

            st.subheader("Accuracy Comparison")

            st.image(
                str(accuracy_chart),
                use_container_width=True
            )

        if balanced_chart.exists():

            st.subheader("Balanced Accuracy Comparison")

            st.image(
                str(balanced_chart),
                use_container_width=True
            )

        if detection_chart.exists():

            st.subheader("Unseen Attack Detection Rate")

            st.image(
                str(detection_chart),
                use_container_width=True
            )

        st.divider()

        # ==================================
        # RESEARCH FINDINGS
        # ==================================

        st.header("Research Findings")

        st.warning(
            "Both experiments achieved 0% detection "
            "of their respective unseen attack classes."
        )

        st.markdown(
            """
            **Key Observations:**

            - The model performs very well under random holdout evaluation.
            - Cross-session evaluation reveals limited generalization.
            - Previously unseen attack classes are classified as BENIGN.
            - High accuracy alone is insufficient for evaluating
              intrusion detection performance.

            **Conclusion:**

            Independent session validation demonstrates the importance
            of evaluating network intrusion detection systems on
            separate traffic sessions and unseen attack categories.
            """
        )

        # ==================================
        # DOWNLOAD RESULTS
        # ==================================

        st.header("Download Experiment Results")

        for filename in [
            "afternoon_to_morning_metrics.json",
            "afternoon_to_morning_predictions.csv",
            "morning_to_afternoon_metrics.json",
            "morning_to_afternoon_predictions.csv"
        ]:

            file_path = VALIDATION_DIR / filename

            if file_path.exists():

                with open(file_path, "rb") as file:

                    st.download_button(
                        label=f"Download {filename}",
                        data=file.read(),
                        file_name=filename,
                        key=f"download_{filename}"
                    )
