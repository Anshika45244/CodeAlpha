import joblib
import numpy as np

# Load the trained model
model = joblib.load(r"C:\Users\user\OneDrive\Documents\ML_Projects\task4\disease_model.pkl")

# Load the saved scaler
scaler = joblib.load(r"C:\Users\user\OneDrive\Documents\ML_Projects\task4\scaler.pkl")

# Example new patient data
# Features order: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
new_patient = np.array([[2, 120, 70, 30, 100, 25.0, 0.5, 35]])

# Scale using the saved scaler
new_patient_scaled = scaler.transform(new_patient)

# Predict
prediction = model.predict(new_patient_scaled)
probability = model.predict_proba(new_patient_scaled)

if prediction[0] == 0:
    print("The patient is predicted to be NON-DIABETIC")
else:
    print("The patient is predicted to be DIABETIC")

print(f"Prediction probabilities (Non-diabetic / Diabetic): {probability[0]}")
