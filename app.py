
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==========================================
# SEPSISGUARD - AI SEPSIS PREDICTION
# ==========================================

st.set_page_config(
    page_title="SepsisGuard AI",
    page_icon="🏥",
    layout="wide"
)

# Load model files
model = joblib.load("SepsisGuard_Model/sepsis_model.pkl")
scaler = joblib.load("SepsisGuard_Model/scaler.pkl")
features = joblib.load("SepsisGuard_Model/feature_names.pkl")

with open("SepsisGuard_Model/model_metadata.json") as f:
    import json
    metadata = json.load(f)

# Header
st.title("🏥 SepsisGuard AI")
st.subheader("AI-Based Early Sepsis Risk Prediction")
st.caption("Educational research prototype using synthetic patient data")

st.warning(
    "NOT FOR CLINICAL USE. This prototype is not validated "
    "for diagnosis, treatment, or patient-care decisions."
)

st.divider()

# Patient Details
st.header("1. Patient Information")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", 18, 100, 45)

with col2:
    sex = st.selectbox("Sex", ["Male", "Female"])

with col3:
    infection = st.selectbox(
        "Suspected Infection",
        ["No", "Yes"]
    )

# Clinical Parameters
st.header("2. Clinical Parameters")

col1, col2 = st.columns(2)

with col1:
    temp = st.number_input("Temperature (°C)", 35.0, 42.0, 37.0)
    hr = st.number_input("Heart Rate (bpm)", 30, 220, 85)
    rr = st.number_input("Respiratory Rate (/min)", 5, 60, 18)
    sbp = st.number_input("Systolic BP (mmHg)", 50, 250, 120)
    map_value = st.number_input("MAP (mmHg)", 30, 180, 85)
    spo2 = st.number_input("SpO2 (%)", 50, 100, 97)

with col2:
    wbc = st.number_input("WBC (10^3/uL)", 0.1, 100.0, 8.5)
    lactate = st.number_input("Lactate (mmol/L)", 0.1, 20.0, 1.2)
    platelets = st.number_input("Platelets (10^3/uL)", 1, 1000, 250)
    creatinine = st.number_input("Creatinine (mg/dL)", 0.1, 20.0, 1.0)
    bilirubin = st.number_input("Bilirubin (mg/dL)", 0.1, 30.0, 0.8)
    gcs = st.number_input("GCS Score", 3, 15, 15)
    urine = st.number_input("Urine Output (mL/kg/hr)", 0.0, 10.0, 1.0)

# qSOFA calculation
qsofa = int(rr >= 22) + int(sbp <= 100) + int(gcs < 15)

st.metric("Calculated qSOFA Score", qsofa)

# Prediction
st.header("3. Sepsis Risk Prediction")

if st.button("Predict Sepsis Risk", type="primary"):

    input_data = {
        "Age_years": age,
        "Suspected_Infection": 1 if infection == "Yes" else 0,
        "Temperature_C": temp,
        "Heart_Rate_bpm": hr,
        "Respiratory_Rate_per_min": rr,
        "Systolic_BP_mmHg": sbp,
        "Mean_Arterial_Pressure_mmHg": map_value,
        "SpO2_percent": spo2,
        "WBC_10^3_per_uL": wbc,
        "Lactate_mmol_L": lactate,
        "Platelets_10^3_per_uL": platelets,
        "Creatinine_mg_dL": creatinine,
        "Bilirubin_mg_dL": bilirubin,
        "GCS_score": gcs,
        "Urine_Output_mL_kg_hr": urine
    }

    if "Sex_Female" in features:
        input_data["Sex_Female"] = 1 if sex == "Female" else 0

    input_df = pd.DataFrame([input_data])

    input_df = input_df.reindex(
        columns=features,
        fill_value=0
    )

    # Apply scaling only for scaled models
    scaled_models = [
        "Logistic Regression", "SVM", "KNN"
    ]

    if metadata["model_name"] in scaled_models:
        input_final = scaler.transform(input_df)
    else:
        input_final = input_df

    prediction = model.predict(input_final)[0]
    probability = model.predict_proba(input_final)[0][1]

    st.divider()
    st.subheader("Prediction Result")

    st.metric(
        "Model-Estimated Sepsis Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    if prediction == 1:
        st.error("Model Output: Sepsis Class (1)")
    else:
        st.success("Model Output: No Sepsis Class (0)")

    st.caption(
        "This is an experimental output from a synthetic-data model, "
        "not a clinically meaningful patient risk estimate."
    )

st.divider()

st.caption(
    "SepsisGuard AI | Machine Learning Research Prototype | "
    "Educational Use Only"
)
