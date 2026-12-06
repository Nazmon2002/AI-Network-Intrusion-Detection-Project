# AI-Based Network Intrusion Detection & Threat Analysis System

An AI-powered network intrusion detection system built using Machine Learning and the CIC-IDS2017 dataset. The system uses a Random Forest classifier to identify network traffic as BENIGN, Bot, or DDoS.

## Features

- Multiclass network traffic classification
- Random Forest machine learning model
- CSV-based traffic prediction
- Model evaluation and performance visualization
- Confusion matrix and classification report
- Feature importance analysis
- SHAP-based model explainability
- Independent validation dashboard
- Interactive Streamlit web interface

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- SHAP
- Streamlit
- Joblib

## Dataset

This project uses the CIC-IDS2017 dataset.

Raw dataset files are not included in this repository. Place the required CSV files inside `data/raw/` before running the data preparation scripts.

## Model Performance

### Random Stratified Holdout Evaluation

| Metric | Result |
|---|---:|
| Accuracy | 99.92% |
| Balanced Accuracy | 97.93% |

### Independent Cross-Session Validation

| Training → Testing | Accuracy | Balanced Accuracy |
|---|---:|---:|
| Afternoon → Morning | 98.96% | 50.00% |
| Morning → Afternoon | 43.20% | 49.90% |

**Important limitation:** The model did not successfully detect the unseen attack class in either cross-session validation experiment. Therefore, the high random holdout accuracy should not be interpreted as proof of generalization to unseen attack types or network sessions.

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd AI-Network-Intrusion-Detection
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it in Windows Git Bash:

```bash
source venv/Scripts/activate
```

Install dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit joblib shap
```

## Run the Application

```bash
streamlit run app/app.py
```

## Future Improvements

- Improve generalization to unseen attack types.
- Evaluate using additional independent datasets.
- Address class imbalance.
- Explore advanced machine learning models.
- Improve real-time network traffic analysis.

## Author

Nazmon Sumi

---

This project was developed for academic and research purposes.