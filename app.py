import streamlit as st
import pandas as pd
import joblib

model = joblib.load("KNN_heart.pkl")
scaler =joblib.load("Scaler.pkl")
expected_columns = joblib.load("columns.pkl")


st.title("Heart Stroke Prediction by akarsh")
st.markdown("Provide the following details to check your heart stroke risk:")

# Collect user input
age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("Sex", ["M", "F"])
chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])
resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
max_hr = st.slider("Max Heart Rate", 60, 220, 150)
exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"])
oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

# When Predict is clicked
if st.button("Predict"):

    input_df = pd.DataFrame({
        "Age": [age],
        "Sex": [1 if sex == "M" else 0],
        "ChestPainType": [chest_pain],
        "RestingBP": [resting_bp],
        "Cholesterol": [cholesterol],
        "FastingBS": [fasting_bs],
        "RestingECG": [resting_ecg],
        "MaxHR": [max_hr],
        "ExerciseAngina": [1 if exercise_angina == "Y" else 0],
        "Oldpeak": [oldpeak],
        "ST_Slope": [st_slope],
    })

    input_df = pd.get_dummies(
        input_df,
        columns=["ChestPainType", "RestingECG", "ST_Slope"],
        drop_first=True,
        dtype=int,
    )

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df.reindex(columns=expected_columns, fill_value=0)

    numeric_cols = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
    input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

    prediction = model.predict(input_df)[0]

    # Show result
    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")