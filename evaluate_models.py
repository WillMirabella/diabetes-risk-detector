"""
Diabetes ML Model Evaluation Script
This script evaluates and compares the performance of both trained models
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import os

# Get paths
script_dir = os.path.dirname(os.path.abspath(__file__))

# Load test data
print("="*60)
print("LOADING TEST DATA AND TRAINED MODELS")
print("="*60)

X_test = np.load(os.path.join(script_dir, 'X_test.npy'), allow_pickle=True)
y_test = np.load(os.path.join(script_dir, 'y_test.npy'), allow_pickle=True)
print(f"✓ Test data loaded ({len(y_test)} patients)")

# Load trained models
with open(os.path.join(script_dir, 'logistic_regression_model.pkl'), 'rb') as f:
    lr_model = pickle.load(f)
print("✓ Logistic Regression model loaded")

with open(os.path.join(script_dir, 'decision_tree_model.pkl'), 'rb') as f:
    dt_model = pickle.load(f)
print("✓ Decision Tree model loaded")
print()

# Evaluate Logistic Regression
print("="*60)
print("MODEL 1: LOGISTIC REGRESSION EVALUATION")
print("="*60)
lr_predictions = lr_model.predict(X_test)
lr_accuracy = accuracy_score(y_test, lr_predictions)
print(f"Accuracy: {lr_accuracy*100:.2f}%")
print()
print("What this means: The model correctly predicted diabetes/no diabetes")
print(f"                 for {int(lr_accuracy*len(y_test))} out of {len(y_test)} patients")
print()
print("Detailed Performance Report:")
print("-" * 60)
print(classification_report(y_test, lr_predictions,
                          target_names=['No Diabetes', 'Has Diabetes']))

# Evaluate Decision Tree
print("="*60)
print("MODEL 2: DECISION TREE EVALUATION")
print("="*60)
dt_predictions = dt_model.predict(X_test)
dt_accuracy = accuracy_score(y_test, dt_predictions)
print(f"Accuracy: {dt_accuracy*100:.2f}%")
print()
print("What this means: The model correctly predicted diabetes/no diabetes")
print(f"                 for {int(dt_accuracy*len(y_test))} out of {len(y_test)} patients")
print()
print("Detailed Performance Report:")
print("-" * 60)
print(classification_report(y_test, dt_predictions,
                          target_names=['No Diabetes', 'Has Diabetes']))

# Comparison
print("="*60)
print("HEAD-TO-HEAD MODEL COMPARISON")
print("="*60)
print(f"Logistic Regression: {lr_accuracy*100:.2f}% accuracy")
print(f"Decision Tree:       {dt_accuracy*100:.2f}% accuracy")
print()

if lr_accuracy > dt_accuracy:
    print(f"🏆 WINNER: Logistic Regression")
    print(f"   Better by {(lr_accuracy-dt_accuracy)*100:.2f} percentage points")
    best_model = "Logistic Regression"
elif dt_accuracy > lr_accuracy:
    print(f"🏆 WINNER: Decision Tree")
    print(f"   Better by {(dt_accuracy-lr_accuracy)*100:.2f} percentage points")
    best_model = "Decision Tree"
else:
    print("🏆 TIE: Both models perform equally well!")
    best_model = "Tie"
print()

# Confusion Matrices Side by Side
print("="*60)
print("CREATING CONFUSION MATRIX COMPARISON")
print("="*60)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Logistic Regression Confusion Matrix
cm_lr = confusion_matrix(y_test, lr_predictions)
disp_lr = ConfusionMatrixDisplay(confusion_matrix=cm_lr,
                                  display_labels=['No Diabetes', 'Has Diabetes'])
disp_lr.plot(ax=axes[0], cmap='Blues')
axes[0].set_title(f'Logistic Regression\nAccuracy: {lr_accuracy*100:.2f}%',
                  fontsize=14, fontweight='bold')
axes[0].grid(False)

# Decision Tree Confusion Matrix
cm_dt = confusion_matrix(y_test, dt_predictions)
disp_dt = ConfusionMatrixDisplay(confusion_matrix=cm_dt,
                                  display_labels=['No Diabetes', 'Has Diabetes'])
disp_dt.plot(ax=axes[1], cmap='Greens')
axes[1].set_title(f'Decision Tree\nAccuracy: {dt_accuracy*100:.2f}%',
                  fontsize=14, fontweight='bold')
axes[1].grid(False)

plt.tight_layout()
comparison_path = os.path.join(script_dir, 'model_comparison.png')
plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
print(f"✓ Comparison visualization saved: {comparison_path}")
print()

# Explain confusion matrix
print("="*60)
print("UNDERSTANDING THE CONFUSION MATRIX")
print("="*60)
print("Each confusion matrix shows a 2x2 grid of results:")
print()
print("  ┌─────────────────────┬──────────────────────┐")
print("  │  True Negatives     │  False Positives     │")
print("  │  (Correctly said    │  (Incorrectly said   │")
print("  │   NO diabetes)      │   HAS diabetes)      │")
print("  ├─────────────────────┼──────────────────────┤")
print("  │  False Negatives    │  True Positives      │")
print("  │  (Incorrectly said  │  (Correctly said     │")
print("  │   NO diabetes)      │   HAS diabetes)      │")
print("  └─────────────────────┴──────────────────────┘")
print()
print("KEY INSIGHTS:")
print("  • High numbers on the diagonal (top-left and bottom-right) = GOOD")
print("  • Low numbers off the diagonal = GOOD")
print("  • False Negatives (bottom-left) are DANGEROUS in medical contexts")
print("    → Model missed diabetes that was actually present")
print("  • False Positives (top-right) are SAFER")
print("    → Model flagged risk, but patient doesn't have diabetes")
print("    → Better to double-check than miss a diagnosis!")
print()

# Detailed breakdown for Logistic Regression
print("="*60)
print("LOGISTIC REGRESSION DETAILED BREAKDOWN")
print("="*60)
print(f"True Negatives (correctly identified no diabetes):  {cm_lr[0,0]}")
print(f"False Positives (incorrectly predicted diabetes):   {cm_lr[0,1]}")
print(f"False Negatives (missed actual diabetes):           {cm_lr[1,0]}")
print(f"True Positives (correctly identified diabetes):     {cm_lr[1,1]}")
print()

# Recommendation
print("="*60)
print("FINAL RECOMMENDATION")
print("="*60)
print(f"For making predictions: Use {best_model}")
print()
print("WHY BOTH MODELS ARE VALUABLE:")
print("  • Logistic Regression: Usually more accurate, faster")
print("  • Decision Tree: Easier to visualize and explain WHY a prediction was made")
print()
print("In real projects, data scientists try MANY models and pick the best!")
print("="*60)
