# ===============================
# Task 4: Disease Prediction
# Dataset: diabetes.csv
# ===============================

# Step 1: Import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import joblib

# Step 2: Load the dataset
df = pd.read_csv(r"C:\Users\user\OneDrive\Documents\ML_Projects\task4\diabetes.csv")
print("First 5 rows of the dataset:")
print(df.head())

# Step 3: Check for missing values
print("\nMissing values in dataset:")
print(df.isnull().sum())

# Step 4: Split features and target
X = df.drop("Outcome", axis=1)  # Features
y = df["Outcome"]               # Target

# Step 5: Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save the scaler for future use
joblib.dump(scaler, "scaler.pkl")

# Step 7: Train Random Forest model
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Step 8: Make predictions
y_pred = rf.predict(X_test)

# Step 9: Evaluate the model
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("ROC-AUC Score:", roc_auc_score(y_test, y_pred))

# Step 10: Visualize confusion matrix
ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.title("Confusion Matrix")
plt.show()

# Step 11: Save the trained model
joblib.dump(rf, "disease_model.pkl")
print("\nModel saved as 'disease_model.pkl'.")
