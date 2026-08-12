# Diabetes Prediction System

A machine learning project that predicts the risk of diabetes based on patient health and demographic data, using the Pima Indians Diabetes dataset.

## Overview

- Performed data preprocessing and cleaning (handling implausible zero-values as missing data, class-aware median imputation)
- Conducted exploratory data analysis (distributions, correlation heatmap)
- Trained and compared 5 machine learning models: Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors, and Support Vector Machine
- Tuned the best-performing model (Random Forest) with `GridSearchCV`
- Evaluated performance using Accuracy, Precision, Recall, F1-score, ROC-AUC, and 5-fold cross-validation

## Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest (tuned)** | **85.7%** | 0.808 | 0.778 | 0.793 | **0.945** |
| Random Forest | 86.4% | 0.824 | 0.778 | 0.800 | 0.946 |
| Decision Tree | 82.5% | 0.755 | 0.741 | 0.748 | 0.912 |
| Support Vector Machine | 83.8% | 0.764 | 0.778 | 0.771 | 0.897 |
| K-Nearest Neighbors | 80.5% | 0.714 | 0.741 | 0.727 | 0.859 |
| Logistic Regression | 70.8% | 0.588 | 0.556 | 0.571 | 0.826 |

**Top predictive features:** Insulin, Glucose, Skin Thickness

## Tech Stack

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn

## Project Structure

```
diabetes_project/
├── diabetes_prediction.py       # Full pipeline: preprocessing → training → evaluation
├── diabetes.csv                 # Pima Indians Diabetes dataset
├── requirements.txt
├── model_comparison_results.csv # Metrics for all 5 models
├── feature_distributions.png
├── correlation_heatmap.png
├── confusion_matrix.png
├── roc_curves.png
├── feature_importance.png
└── README.md
```

## How to Run

```bash
git clone https://github.com/ImanSalameh/diabetes-prediction-system.git
cd diabetes-prediction-system
pip install -r requirements.txt
python diabetes_prediction.py
```

The script prints all metrics to the console and regenerates all chart/CSV outputs in the project folder.

## Dataset

[Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) — 768 patient records, 8 health/demographic features, binary outcome (diabetic / non-diabetic).

## License

MIT
