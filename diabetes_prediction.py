"""
================================================================================
DIABETES PREDICTION SYSTEM
================================================================================
A machine learning project to predict the risk of diabetes based on patient
health and demographic data.

Dataset : Pima Indians Diabetes Dataset (768 patients, 8 features + outcome)
Tools   : Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

RANDOM_STATE = 42
sns.set_style("whitegrid")

# ==============================================================================
# 1. LOAD DATA
# ==============================================================================
print("=" * 80)
print("STEP 1: LOADING DATA")
print("=" * 80)

df = pd.read_csv("diabetes.csv")
print(f"Dataset shape: {df.shape}")
print(f"\nColumns: {list(df.columns)}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nClass distribution (Outcome):\n{df['Outcome'].value_counts()}")
print(f"Diabetes prevalence: {df['Outcome'].mean()*100:.1f}%")

# ==============================================================================
# 2. DATA PREPROCESSING & CLEANING
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 2: DATA PREPROCESSING")
print("=" * 80)

print("\nMissing values (raw):")
print(df.isnull().sum())

print(f"\nBasic statistics:\n{df.describe()}")

# In this dataset, biologically impossible zeros (e.g. 0 glucose, 0 BMI)
# actually represent missing data. We treat them as NaN, then impute.
zero_as_missing_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

print("\nZero-value counts in columns where zero is biologically implausible:")
for col in zero_as_missing_cols:
    n_zero = (df[col] == 0).sum()
    print(f"  {col}: {n_zero} zeros ({n_zero/len(df)*100:.1f}%)")

df_clean = df.copy()
df_clean[zero_as_missing_cols] = df_clean[zero_as_missing_cols].replace(0, np.nan)

print(f"\nMissing values after converting implausible zeros to NaN:")
print(df_clean.isnull().sum())

# Impute missing values with the median, grouped by outcome class to preserve
# signal (diabetic vs non-diabetic patients differ in these distributions).
for col in zero_as_missing_cols:
    df_clean[col] = df_clean.groupby("Outcome")[col].transform(
        lambda x: x.fillna(x.median())
    )

print(f"\nMissing values after imputation: {df_clean.isnull().sum().sum()}")

# Remove duplicate rows if any
n_dupes = df_clean.duplicated().sum()
df_clean = df_clean.drop_duplicates()
print(f"Duplicate rows removed: {n_dupes}")

# ==============================================================================
# 3. EXPLORATORY DATA ANALYSIS
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 3: EXPLORATORY DATA ANALYSIS")
print("=" * 80)

fig, axes = plt.subplots(3, 3, figsize=(15, 12))
for i, col in enumerate(df_clean.columns[:-1]):
    ax = axes[i // 3, i % 3]
    sns.histplot(data=df_clean, x=col, hue="Outcome", kde=True, ax=ax, palette=["#4C72B0", "#DD8452"])
    ax.set_title(col)
plt.tight_layout()
plt.savefig("feature_distributions.png", dpi=120)
plt.close()
print("Saved: feature_distributions.png")

plt.figure(figsize=(10, 8))
corr = df_clean.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=120)
plt.close()
print("Saved: correlation_heatmap.png")

print(f"\nFeatures most correlated with Outcome:")
print(corr["Outcome"].sort_values(ascending=False))

# ==============================================================================
# 4. FEATURE ENGINEERING & TRAIN/TEST SPLIT
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 4: FEATURE ENGINEERING & SPLITTING DATA")
print("=" * 80)

X = df_clean.drop("Outcome", axis=1)
y = df_clean["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

# Feature scaling - important for Logistic Regression, KNN, and SVM
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================================================================
# 5. MODEL TRAINING - COMPARE MULTIPLE ALGORITHMS
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 5: TRAINING & COMPARING MODELS")
print("=" * 80)

models = {
    "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=5),
    "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=200),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=11),
    "Support Vector Machine": SVC(probability=True, random_state=RANDOM_STATE),
}

results = []
trained_models = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="accuracy")

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
        "CV Accuracy (mean)": cv_scores.mean(),
        "CV Accuracy (std)": cv_scores.std(),
    }
    results.append(metrics)
    trained_models[name] = model
    print(f"\n{name}:")
    for k, v in metrics.items():
        if k != "Model":
            print(f"  {k}: {v:.4f}")

results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
print("\n" + "-" * 80)
print("MODEL COMPARISON SUMMARY (sorted by ROC-AUC)")
print("-" * 80)
print(results_df.to_string(index=False))

# ==============================================================================
# 6. HYPERPARAMETER TUNING (best model: Random Forest, typically)
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 6: HYPERPARAMETER TUNING (Random Forest)")
print("=" * 80)

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [4, 6, 8, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE),
    param_grid, cv=5, scoring="roc_auc", n_jobs=-1
)
grid_search.fit(X_train_scaled, y_train)

print(f"Best parameters: {grid_search.best_params_}")
print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")

best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test_scaled)
y_proba_best = best_model.predict_proba(X_test_scaled)[:, 1]

print(f"\nTuned Random Forest - Test Set Performance:")
print(f"  Accuracy : {accuracy_score(y_test, y_pred_best):.4f}")
print(f"  Precision: {precision_score(y_test, y_pred_best):.4f}")
print(f"  Recall   : {recall_score(y_test, y_pred_best):.4f}")
print(f"  F1-Score : {f1_score(y_test, y_pred_best):.4f}")
print(f"  ROC-AUC  : {roc_auc_score(y_test, y_proba_best):.4f}")

# ==============================================================================
# 7. MODEL EVALUATION - CONFUSION MATRIX & ROC CURVE
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 7: DETAILED EVALUATION OF FINAL MODEL")
print("=" * 80)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, target_names=["No Diabetes", "Diabetes"]))

cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Diabetes", "Diabetes"],
            yticklabels=["No Diabetes", "Diabetes"])
plt.title("Confusion Matrix - Tuned Random Forest")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
plt.close()
print("Saved: confusion_matrix.png")

# ROC curves for all models
plt.figure(figsize=(8, 6))
for name, model in trained_models.items():
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

fpr_best, tpr_best, _ = roc_curve(y_test, y_proba_best)
plt.plot(fpr_best, tpr_best, label=f"Tuned Random Forest (AUC = {roc_auc_score(y_test, y_proba_best):.3f})",
         linewidth=2.5, linestyle="--")
plt.plot([0, 1], [0, 1], "k--", alpha=0.3)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Model Comparison")
plt.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=120)
plt.close()
print("Saved: roc_curves.png")

# Feature importance from the tuned Random Forest
importances = pd.Series(best_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print(f"\nFeature Importances (Random Forest):\n{importances}")

plt.figure(figsize=(8, 5))
sns.barplot(x=importances.values, y=importances.index, palette="viridis")
plt.title("Feature Importance - Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)
plt.close()
print("Saved: feature_importance.png")

# ==============================================================================
# 8. SAVE FINAL RESULTS
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 8: SUMMARY")
print("=" * 80)

results_df.to_csv("model_comparison_results.csv", index=False)
print("Saved: model_comparison_results.csv")

print(f"""
FINAL MODEL: Tuned Random Forest Classifier
  Test Accuracy : {accuracy_score(y_test, y_pred_best):.1%}
  Test ROC-AUC  : {roc_auc_score(y_test, y_proba_best):.3f}
  Top predictor : {importances.index[0]} ({importances.iloc[0]:.3f})

All outputs saved to the project folder:
  - feature_distributions.png
  - correlation_heatmap.png
  - confusion_matrix.png
  - roc_curves.png
  - feature_importance.png
  - model_comparison_results.csv
""")
