import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

# Load Dataset
df = pd.read_csv("dataset.csv")
target_column = 'deadlock'

# Features aur target ko alag kiya
X = pd.get_dummies(df.drop(columns=[target_column]))
y = df[target_column]

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

#  Logistic Regression Model
print(" Logistic Regression Evaluation")

# Model initialize karna
log_model = LogisticRegression(max_iter=1000, solver='liblinear',class_weight='balanced')
log_model.fit(X_train, y_train)                                       # training 
y_pred_log = log_model.predict(X_test)                     # test data ke predictions
y_prob_log = log_model.predict_proba(X_test)[:, 1]             # Probability predictions for ROC

# Evaluation metric
acc_log = accuracy_score(y_test, y_pred_log)
print(f"Accuracy: {acc_log*100:.2f}%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_log))
print("\nClassification Report:\n", classification_report(y_test, y_pred_log))

# Cross validation
scores_log = cross_val_score(log_model, X, y, cv=5)                 # 5 fold cross validation
print("\nCross-Validation Scores:", scores_log)
print("Mean Accuracy:", round(np.mean(scores_log)*100, 2), "%")

# Feature importance (coefficients) for logistic regression
coefficients = pd.Series(log_model.coef_[0], index=X.columns)
print("\nTop 10 Influential Features (Logistic Regression):\n", coefficients.sort_values(ascending=False).head(10))

# ROC Curve
fpr_log, tpr_log, _ = roc_curve(y_test, y_prob_log)
roc_auc_log = auc(fpr_log, tpr_log)

plt.figure(figsize=(7, 5))
plt.plot(fpr_log, tpr_log, color='blue', label=f'ROC Curve (AUC = {roc_auc_log:.2f})')
plt.plot([0, 1], [0, 1], color='red', linestyle='--')              # diagonal reference k liye
plt.title("ROC Curve - Logistic Regression")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

# Random Forest Model
print("=" * 70)
print(" Random Forest Evaluation")

rf_model = RandomForestClassifier(
    n_estimators=100, criterion='entropy', max_depth=10, random_state=42,class_weight='balanced'
)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

# Evaluation metrics
acc_rf = accuracy_score(y_test, y_pred_rf)
print(f"Accuracy: {acc_rf*100:.2f}%")

# Confusion matrix
cm_rf = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(6, 4))
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens')
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print("\nClassification Report:\n", classification_report(y_test, y_pred_rf))

# Cross validation
scores_rf = cross_val_score(rf_model, X, y, cv=5)
print("\nCross-Validation Scores:", scores_rf)
print("Mean Accuracy:", round(np.mean(scores_rf)*100, 2), "%")

# Feature importance
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False).head(10)
print("\nTop 10 Important Features (Random Forest):\n", top_features)

plt.figure(figsize=(8, 5))
top_features.plot(kind='bar', color='skyblue')
plt.title("Top 10 Important Features - Random Forest")
plt.ylabel("Feature Importance")
plt.show()

# ROC Curve
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
roc_auc_rf = auc(fpr_rf, tpr_rf)

plt.figure(figsize=(7, 5))
plt.plot(fpr_rf, tpr_rf, color='green', label=f'Random Forest (AUC = {roc_auc_rf:.2f})')
plt.plot(fpr_log, tpr_log, color='blue', linestyle='--', label=f'Logistic Regression (AUC = {roc_auc_log:.2f})')
plt.plot([0, 1], [0, 1], color='red', linestyle='--')
plt.title("ROC Curve Comparison - Logistic Regression vs Random Forest")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

print("=" * 70)
print(" Model Evaluation Completed Successfully")
print("=" * 70)
