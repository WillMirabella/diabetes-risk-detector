"""
Diabetes ML Model Training Script
This script trains two machine learning models: Logistic Regression and Decision Tree
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
import matplotlib.pyplot as plt
import pickle
import os

# Get the path to the dataset
script_dir = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(script_dir, '..', 'Diabetes dataset.csv')

# Load the dataset
print("="*60)
print("LOADING DATASET")
print("="*60)
df = pd.read_csv(dataset_path)
print("✓ Dataset loaded successfully!")
print()

# Separate features (X) and target (y)
# Drop the 'No' column (row index) and 'Outcome' column
X = df.drop(columns=['No', 'Outcome'])
y = df['Outcome']

print("="*60)
print("PREPARING DATA")
print("="*60)
print("Features (X) shape:", X.shape)
print("Target (y) shape:", y.shape)
print("\nFeature columns used for prediction:")
for i, col in enumerate(X.columns, 1):
    print(f"  {i}. {col}")
print()

# Split into training and testing sets (80/20 split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("="*60)
print("TRAIN/TEST SPLIT (80/20)")
print("="*60)
print(f"Training set: {X_train.shape[0]} patients ({X_train.shape[0]/len(df)*100:.0f}%)")
print(f"Testing set: {X_test.shape[0]} patients ({X_test.shape[0]/len(df)*100:.0f}%)")
print()
print("NOTE: The model will ONLY see the training data during learning.")
print("The test data is kept separate to check if the model truly learned.")
print()

# Train Model 1: Logistic Regression
print("="*60)
print("MODEL 1: TRAINING LOGISTIC REGRESSION")
print("="*60)
print("How it works: Calculates a weighted score from all features")
print("              to predict diabetes probability")
print()
print("Training in progress...")

lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)
print("✓ Logistic Regression training complete!")
print()

# Train Model 2: Decision Tree
print("="*60)
print("MODEL 2: TRAINING DECISION TREE")
print("="*60)
print("How it works: Asks yes/no questions about your health")
print("              and follows a flowchart to a prediction")
print()
print("Training in progress...")

dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_model.fit(X_train, y_train)
print("✓ Decision Tree training complete!")
print()

# Visualize the Decision Tree
print("="*60)
print("CREATING DECISION TREE VISUALIZATION")
print("="*60)
plt.figure(figsize=(20, 10))
tree.plot_tree(dt_model,
               feature_names=X.columns,
               class_names=['No Diabetes', 'Has Diabetes'],
               filled=True,
               rounded=True,
               fontsize=10)
plt.title("Decision Tree for Diabetes Prediction", fontsize=16, fontweight='bold', pad=20)

tree_viz_path = os.path.join(script_dir, 'decision_tree.png')
plt.savefig(tree_viz_path, dpi=150, bbox_inches='tight')
print(f"✓ Decision tree visualization saved as: {tree_viz_path}")
print()
print("TIP: Open the PNG file to see how the model makes decisions!")
print("     Each box shows a question, and the colors show predictions.")
print()

# Save both trained models
print("="*60)
print("SAVING TRAINED MODELS")
print("="*60)

lr_model_path = os.path.join(script_dir, 'logistic_regression_model.pkl')
with open(lr_model_path, 'wb') as f:
    pickle.dump(lr_model, f)
print(f"✓ Logistic Regression model saved: {lr_model_path}")

dt_model_path = os.path.join(script_dir, 'decision_tree_model.pkl')
with open(dt_model_path, 'wb') as f:
    pickle.dump(dt_model, f)
print(f"✓ Decision Tree model saved: {dt_model_path}")
print()

# Save test data for evaluation
X_test_path = os.path.join(script_dir, 'X_test.npy')
y_test_path = os.path.join(script_dir, 'y_test.npy')
np.save(X_test_path, X_test)
np.save(y_test_path, y_test)
print(f"✓ Test data saved for evaluation")
print()

print("="*60)
print("TRAINING COMPLETE!")
print("="*60)
print("What just happened:")
print("  1. Loaded 768 patient records")
print("  2. Split into 614 training + 154 testing patients")
print("  3. Trained Logistic Regression model")
print("  4. Trained Decision Tree model")
print("  5. Saved both models for future use")
print()
print("Next step: Run evaluate_models.py to see which model is better!")
print("="*60)
