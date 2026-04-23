import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_curve, auc

# Load dataset
df = pd.read_csv("dataset.csv")
if 'Process' in df.columns:
    df = df.drop(columns=['Process'])

# Target column
target_column = 'deadlock'
X = df.drop(columns=[target_column])
y = df[target_column]

# Train/test split
if len(np.unique(y)) > 1 and len(y) > 2:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

# Decision Tree Model
dt_model = DecisionTreeClassifier(
    criterion='entropy', max_depth=6, min_samples_split=2, random_state=42,class_weight='balanced'
)
dt_model.fit(X_train, y_train)
y_pred = dt_model.predict(X_test)

# Evaluation Metrics
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("="*60)
print("Decision Tree Evaluation")
print("="*60)
print(f"Accuracy: {acc*100:.2f}%")
print(f"Precision: {prec*100:.2f}%")
print(f"Recall: {rec*100:.2f}%")
print(f"F1 Score: {f1*100:.2f}%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

# Cross validation
cv_scores = cross_val_score(dt_model, X, y, cv=5)
print("Cross-Validation Scores:", np.round(cv_scores, 2))
print("Mean CV Accuracy:", round(np.mean(cv_scores)*100, 2), "%")

# Feature Importance
importance = pd.Series(dt_model.feature_importances_, index=X.columns)
print("\nTop 10 Important Features:\n", importance.sort_values(ascending=False).head(10))

# ROC Curve (if 2 classes)
if len(np.unique(y_test)) == 2:
    if hasattr(dt_model, "predict_proba"):
        y_prob = dt_model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(7,5))
        plt.plot(fpr, tpr, color='blue', label=f'Decision Tree (AUC = {roc_auc:.2f})')
        plt.plot([0,1],[0,1], color='red', linestyle='--')
        plt.title("ROC Curve - Decision Tree")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        plt.show()
else:
    print("⚠ ROC curve cannot be plotted: Test set does not have both classes.")

# Visualize Tree
plt.figure(figsize=(20,12))
plot_tree(dt_model, filled=True, feature_names=X.columns, class_names=[str(c) for c in dt_model.classes_],
          rounded=True, fontsize=10)
plt.title("Decision Tree for Deadlock Detection")
plt.show()

# Textual form summary
tree_rules = export_text(dt_model, feature_names=list(X.columns))
print("\nDecision Tree Rules:\n", tree_rules)
