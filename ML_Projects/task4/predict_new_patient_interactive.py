import joblib
import numpy as np

# Load model and scaler
model = joblib.load(r"C:\Users\user\OneDrive\Documents\ML_Projects\task4\disease_model.pkl")
scaler = joblib.load(r"C:\Users\user\OneDrive\Documents\ML_Projects\task4\scaler.pkl")

# Function to safely get float input
def get_float(prompt):
    while True:
        try:
            value = float(input(prompt))
            return value
        except ValueError:
            print("Please enter a valid number.")

# Get patient data
print("Enter patient details:")
pregnancies = get_float("Number of pregnancies: ")
glucose = get_float("Glucose level: ")
blood_pressure = get_float("Blood Pressure: ")
skin_thickness = get_float("Skin Thickness: ")
insulin = get_float("Insulin: ")
bmi = get_float("BMI: ")
dpf = get_float("Diabetes Pedigree Function: ")
age = get_float("Age: ")

# Prepare data and scale
new_patient = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
new_patient_scaled = scaler.transform(new_patient)

# Predict
prediction = model.predict(new_patient_scaled)
probability = model.predict_proba(new_patient_scaled)

if prediction[0] == 0:
    print("\nThe patient is predicted to be NON-DIABETIC")
else:
    print("\nThe patient is predicted to be DIABETIC")

print(f"Prediction probabilities (Non-diabetic / Diabetic): {probability[0]}")
