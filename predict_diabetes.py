"""
Interactive Diabetes Risk Prediction Tool
This script allows users to input their own health data and get a diabetes risk prediction
"""

import pandas as pd
import pickle
import os
from datetime import datetime

# Get paths
script_dir = os.path.dirname(os.path.abspath(__file__))

# Load the trained model (using Logistic Regression as it typically performs better)
model_path = os.path.join(script_dir, 'logistic_regression_model.pkl')

try:
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    print("ERROR: Model file not found!")
    print("Please run train_models.py first to train the model.")
    exit(1)

# Display welcome message
print()
print("="*60)
print("     DIABETES RISK PREDICTION TOOL")
print("="*60)
print()
print("This tool uses machine learning to predict diabetes risk based")
print("on your health measurements. Please enter your information below.")
print()
print("⚠️  IMPORTANT MEDICAL DISCLAIMER:")
print("    This is for EDUCATIONAL PURPOSES ONLY!")
print("    This is NOT a substitute for professional medical diagnosis.")
print("    Always consult a qualified healthcare professional for")
print("    medical advice, diagnosis, and treatment.")
print("="*60)
print()

# Collect user input with helpful context
print("Please enter your health information:")
print()

# Input 1: Pregnancies
print("─" * 60)
print("1. PREGNANCIES")
print("   How many times have you been pregnant?")
print("   (Enter 0 if not applicable)")
while True:
    try:
        pregnancies = int(input("   → Enter number: "))
        if pregnancies >= 0:
            break
        print("   ⚠️  Please enter a non-negative number")
    except ValueError:
        print("   ⚠️  Please enter a valid number")

# Input 2: Glucose
print()
print("─" * 60)
print("2. GLUCOSE LEVEL")
print("   What is your blood glucose level? (mg/dL)")
print("   Normal fasting glucose: 70-100 mg/dL")
print("   Pre-diabetes: 100-125 mg/dL")
print("   Diabetes: 126+ mg/dL")
while True:
    try:
        glucose = float(input("   → Enter glucose level: "))
        if 0 < glucose < 300:
            break
        print("   ⚠️  Please enter a realistic value (0-300 mg/dL)")
    except ValueError:
        print("   ⚠️  Please enter a valid number")

# Input 3: Blood Pressure
print()
print("─" * 60)
print("3. BLOOD PRESSURE (Diastolic)")
print("   What is your diastolic blood pressure? (mm Hg)")
print("   Normal: 60-80 mm Hg")
print("   Elevated: 80-89 mm Hg")
print("   High: 90+ mm Hg")
while True:
    try:
        blood_pressure = float(input("   → Enter blood pressure: "))
        if 0 < blood_pressure < 200:
            break
        print("   ⚠️  Please enter a realistic value (0-200 mm Hg)")
    except ValueError:
        print("   ⚠️  Please enter a valid number")

# Input 4: Skin Thickness
print()
print("─" * 60)
print("4. SKIN THICKNESS")
print("   What is your triceps skin fold thickness? (mm)")
print("   Typical range: 10-50 mm")
print("   (Enter 20 if you don't know)")
while True:
    try:
        skin_thickness = float(input("   → Enter skin thickness: "))
        if skin_thickness >= 0:
            break
        print("   ⚠️  Please enter a non-negative number")
    except ValueError:
        print("   ⚠️  Please enter a valid number")

# Input 5: Insulin
print()
print("─" * 60)
print("5. INSULIN LEVEL")
print("   What is your 2-hour serum insulin? (mu U/ml)")
print("   Normal fasting: 16-166 mu U/ml")
print("   (Enter 0 if unknown)")
while True:
    try:
        insulin = float(input("   → Enter insulin level: "))
        if insulin >= 0:
            break
        print("   ⚠️  Please enter a non-negative number")
    except ValueError:
        print("   ⚠️  Please enter a valid number")

# Input 6: BMI
print()
print("─" * 60)
print("6. BODY MASS INDEX (BMI)")
print("   What is your BMI?")
print("   Calculate: weight (kg) ÷ [height (m)]²")
print("   Underweight: < 18.5")
print("   Normal: 18.5-24.9")
print("   Overweight: 25-29.9")
print("   Obese: 30+")
while True:
    try:
        bmi = float(input("   → Enter BMI: "))
        if 10 < bmi < 70:
            break
        print("   ⚠️  Please enter a realistic BMI (10-70)")
    except ValueError:
        print("   ⚠️  Please enter a valid number")

# Input 7: Diabetes Pedigree Function
print()
print("─" * 60)
print("7. DIABETES PEDIGREE FUNCTION")
print("   This is a genetic/family history score (0.0 to 2.5)")
print("   Higher = more family history of diabetes")
print("   (Enter 0.5 if you don't know)")
while True:
    try:
        dpf = float(input("   → Enter value: "))
        if 0 <= dpf <= 3:
            break
        print("   ⚠️  Please enter a value between 0 and 3")
    except ValueError:
        print("   ⚠️  Please enter a valid number")

# Input 8: Age
print()
print("─" * 60)
print("8. AGE")
print("   What is your age in years?")
while True:
    try:
        age = int(input("   → Enter age: "))
        if 0 < age < 120:
            break
        print("   ⚠️  Please enter a realistic age (1-120)")
    except ValueError:
        print("   ⚠️  Please enter a valid number")

# Create feature array in the correct order
user_data = pd.DataFrame({
    'Pregnancies': [pregnancies],
    'Glucose': [glucose],
    'BloodPressure': [blood_pressure],
    'SkinThickness': [skin_thickness],
    'Insulin': [insulin],
    'BMI': [bmi],
    'DiabetesPedigreeFunction': [dpf],
    'Age': [age]
})

# Display input summary
print()
print("="*60)
print("YOUR INPUT SUMMARY")
print("="*60)
print(f"  Pregnancies:             {pregnancies}")
print(f"  Glucose:                 {glucose} mg/dL")
print(f"  Blood Pressure:          {blood_pressure} mm Hg")
print(f"  Skin Thickness:          {skin_thickness} mm")
print(f"  Insulin:                 {insulin} mu U/ml")
print(f"  BMI:                     {bmi:.1f}")
print(f"  Diabetes Pedigree:       {dpf:.3f}")
print(f"  Age:                     {age} years")
print("="*60)
print()

# Make prediction
prediction = model.predict(user_data)[0]
probability = model.predict_proba(user_data)[0]

# Display result
print()
print("="*60)
print("PREDICTION RESULT")
print("="*60)
print()

if prediction == 1:
    print("⚠️  ELEVATED RISK DETECTED")
    print()
    print(f"    The model predicts you MAY have diabetes")
    print(f"    Confidence: {probability[1]*100:.1f}%")
    print()
    print("    This means: Based on your health measurements, the model")
    print("                found patterns similar to patients who were")
    print("                diagnosed with diabetes.")
    print()
    print("    ⚡ RECOMMENDED ACTION:")
    print("       → Consult a healthcare provider IMMEDIATELY")
    print("       → Get proper medical testing and diagnosis")
    print("       → Do NOT self-diagnose based on this tool")
    risk_level = "ELEVATED RISK"
else:
    print("✓  LOW RISK DETECTED")
    print()
    print(f"   The model predicts you likely do NOT have diabetes")
    print(f"   Confidence: {probability[0]*100:.1f}%")
    print()
    print("   This means: Based on your health measurements, the model")
    print("               did not find strong patterns associated with")
    print("               diabetes.")
    print()
    print("   💡 RECOMMENDED ACTION:")
    print("      → Maintain healthy lifestyle habits")
    print("      → Get regular health checkups")
    print("      → Monitor glucose levels periodically")
    print("      → This is NOT a guarantee - still consult your doctor")
    risk_level = "LOW RISK"

print()
print("="*60)
print("CRITICAL DISCLAIMER")
print("="*60)
print("This prediction is generated by a machine learning model")
print("trained on historical data. It is NOT a medical diagnosis.")
print()
print("IMPORTANT:")
print("  • This tool has ~77% accuracy (NOT 100%)")
print("  • It can make mistakes (false positives and false negatives)")
print("  • Only a licensed medical professional can diagnose diabetes")
print("  • Proper diagnosis requires: blood tests, medical history,")
print("    physical examination, and professional interpretation")
print()
print("DO NOT make medical decisions based solely on this tool!")
print("="*60)
print()

# Option to save the prediction
save_choice = input("Would you like to save this prediction to a file? (yes/no): ")

if save_choice.lower() in ['yes', 'y']:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = os.path.join(script_dir, f'prediction_{timestamp}.txt')

    with open(filename, 'w') as f:
        f.write("DIABETES RISK PREDICTION REPORT\n")
        f.write("="*60 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*60 + "\n\n")

        f.write("INPUT DATA:\n")
        f.write("-"*60 + "\n")
        f.write(f"  Pregnancies:             {pregnancies}\n")
        f.write(f"  Glucose:                 {glucose} mg/dL\n")
        f.write(f"  Blood Pressure:          {blood_pressure} mm Hg\n")
        f.write(f"  Skin Thickness:          {skin_thickness} mm\n")
        f.write(f"  Insulin:                 {insulin} mu U/ml\n")
        f.write(f"  BMI:                     {bmi:.1f}\n")
        f.write(f"  Diabetes Pedigree:       {dpf:.3f}\n")
        f.write(f"  Age:                     {age} years\n")
        f.write("\n")

        f.write("PREDICTION:\n")
        f.write("-"*60 + "\n")
        f.write(f"  Risk Level: {risk_level}\n")
        f.write(f"  Confidence: {max(probability)*100:.1f}%\n")
        f.write("\n")

        f.write("DISCLAIMER:\n")
        f.write("-"*60 + "\n")
        f.write("This is for educational purposes only.\n")
        f.write("NOT a substitute for professional medical diagnosis.\n")
        f.write("Always consult qualified healthcare professionals.\n")

    print(f"\n✓ Prediction saved to: {filename}")
    print()

print("Thank you for using the Diabetes Risk Prediction Tool!")
print("Stay healthy and consult medical professionals for proper care.")
print()
