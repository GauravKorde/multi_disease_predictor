# Multi-Disease Prediction System

A unified 3-tab **Streamlit** web application predicting **Diabetes**, **Heart Disease**, and **Liver Disease** risk probabilities from tabular clinical inputs using serialized `joblib` pipelines.

## Models & Datasets

| Condition | Dataset (`data/`) | Rows | Model Pipeline (`models/`) |
| :--- | :--- | :---: | :--- |
| **Diabetes** | `diabetes.csv` | 768 | `diabetes_DecisionTree_tuned.pkl` (`Pipeline`: preprocessing + tuned `DecisionTreeClassifier`) |
| **Heart Disease** | `heart_cleveland_upload.csv` | 297 | `heart_CatBoost_tuned.pkl` (tuned CatBoost classifier) |
| **Liver Disease** | `indian_liver_patient.csv` | 583 | `Liver_RandomForest.pkl` (`Pipeline`: preprocessing + `RandomForestClassifier`) |

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Notes & Disclaimer
- This project is an **educational ML demo**, not a medical diagnostic tool.
- The original training notebooks were not committed to this repository, so held-out classification metrics (F1, ROC-AUC, confusion matrices) are omitted here rather than estimated on the training data.
- Reproducible cross-validation notebooks with precision/recall/ROC-AUC reporting are planned as a follow-up update.
