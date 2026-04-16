import streamlit as st
import pickle
import numpy as np

# ==============================
# Load Model
# ==============================
with open("mode.pkl", "rb") as f:
    model, scaler = pickle.load(f)

# ==============================
# UI Title
# ==============================
st.set_page_config(page_title="Diabetes Predictor", layout="centered")

st.title("🩺 Diabetes Prediction App")
st.write("Enter patient details to predict diabetes")

# ==============================
# Input Fields
# ==============================
pregnancies = st.number_input("Pregnancies", 0, 20, 1)
glucose = st.number_input("Glucose Level", 0, 300, 120)
blood_pressure = st.number_input("Blood Pressure", 0, 200, 70)
skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)
insulin = st.number_input("Insulin Level", 0, 900, 80)
bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
age = st.number_input("Age", 1, 120, 25)

# ==============================
# Prediction Button
# ==============================
if st.button("Predict"):

    input_data = np.array([
        pregnancies, glucose, blood_pressure,
        skin_thickness, insulin, bmi, dpf, age
    ]).reshape(1, -1)

    # Scale
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    # Result
    if prediction == 1:
        st.error(f"⚠️ Diabetic (Confidence: {round(probability*100,2)}%)")
    else:
        st.success(f"✅ Not Diabetic (Confidence: {round(probability*100,2)}%)")