"""
Diabetes Dataset Exploration Script
This script loads the diabetes dataset and performs initial data exploration.
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

# Get the path to the dataset (one level up from this script)
script_dir = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(script_dir, '..', 'Diabetes dataset.csv')

# Load the diabetes dataset from CSV
print("="*60)
print("LOADING DIABETES DATASET")
print("="*60)
df = pd.read_csv(dataset_path)
print("✓ Dataset loaded successfully!\n")

# Display first 10 rows
print("="*60)
print("FIRST 10 PATIENTS IN THE DATASET")
print("="*60)
print(df.head(10))
print()

# Dataset shape
print("="*60)
print("DATASET OVERVIEW")
print("="*60)
print(f"Total patients: {df.shape[0]}")
print(f"Total columns: {df.shape[1]}")
print()

# Column information
print("="*60)
print("WHAT EACH COLUMN MEANS")
print("="*60)
print("- Pregnancies: Number of times pregnant")
print("- Glucose: Plasma glucose concentration (mg/dL)")
print("- BloodPressure: Diastolic blood pressure (mm Hg)")
print("- SkinThickness: Triceps skin fold thickness (mm)")
print("- Insulin: 2-Hour serum insulin (mu U/ml)")
print("- BMI: Body mass index (weight in kg / height in m²)")
print("- DiabetesPedigreeFunction: Diabetes heredity score")
print("- Age: Age in years")
print("- Outcome: 0 = No diabetes, 1 = Has diabetes")
print()

# Check for missing values
print("="*60)
print("DATA QUALITY CHECK")
print("="*60)
print("Missing values per column:")
print(df.isnull().sum())
print()

# Basic statistics
print("="*60)
print("STATISTICAL SUMMARY")
print("="*60)
print(df.describe())
print()

# Class distribution
print("="*60)
print("DIABETES OUTCOME DISTRIBUTION")
print("="*60)
outcome_counts = df['Outcome'].value_counts()
print(f"No diabetes (0): {outcome_counts[0]} patients ({outcome_counts[0]/len(df)*100:.1f}%)")
print(f"Has diabetes (1): {outcome_counts[1]} patients ({outcome_counts[1]/len(df)*100:.1f}%)")
print()

# Simple visualization: Glucose levels by outcome
print("="*60)
print("CREATING GLUCOSE DISTRIBUTION VISUALIZATION")
print("="*60)
plt.figure(figsize=(10, 6))
df[df['Outcome']==0]['Glucose'].hist(alpha=0.5, label='No Diabetes', bins=30, color='blue')
df[df['Outcome']==1]['Glucose'].hist(alpha=0.5, label='Has Diabetes', bins=30, color='red')
plt.xlabel('Glucose Level (mg/dL)', fontsize=12)
plt.ylabel('Number of Patients', fontsize=12)
plt.title('Glucose Levels: Diabetes vs No Diabetes', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(axis='y', alpha=0.3)

# Save the visualization
viz_path = os.path.join(script_dir, 'glucose_distribution.png')
plt.savefig(viz_path, dpi=150, bbox_inches='tight')
print(f"✓ Visualization saved as: {viz_path}")
print()

print("="*60)
print("KEY OBSERVATIONS")
print("="*60)
print("1. The dataset contains", df.shape[0], "patient records")
print("2. There are", df.shape[1]-1, "health features used for prediction")
print("3. Patients WITH diabetes tend to have HIGHER glucose levels")
print("4. This pattern is what the machine learning model will learn!")
print("="*60)
