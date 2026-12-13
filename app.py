import joblib
import pandas as pd
import streamlit as st

# 1. Page Configuration
st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="❤️",
    layout="centered",
)

st.title("❤️ Heart Disease Risk Prediction")
st.write(
    "Enter the patient's clinical parameters below to predict heart disease"
    " risk using the trained Support Vector Classifier (SVC)."
)


# 2. Load Saved Artifacts (Cached for fast reloads)
@st.cache_resource
def load_artifacts():
    model = joblib.load("SVC_Heart (1).pkl")
    scaler = joblib.load("SVC_Scaler (1).pkl")
    columns = joblib.load("SVC_Columns (1).pkl")
    return model, scaler, columns


model, scaler, expected_columns = load_artifacts()

# 3. User Input Form
with st.form("prediction_form"):
    st.subheader("Patient Vitals & Demographics")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age (years)", min_value=1, max_value=120, value=45
        )
        sex = st.selectbox("Sex", options=["M", "F"])
        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=0,
            max_value=300,
            value=130,
        )
        cholesterol = st.number_input(
            "Cholesterol (mg/dl)", min_value=0, max_value=700, value=220
        )
        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            options=[0, 1],
            format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
        )

    with col2:
        max_hr = st.number_input(
            "Maximum Heart Rate Achieved", min_value=50, max_value=250, value=150
        )
        chest_pain = st.selectbox(
            "Chest Pain Type",
            options=["ASY", "ATA", "NAP", "TA"],
            help=(
                "ASY: Asymptomatic | ATA: Atypical Angina | NAP: Non-Anginal"
                " Pain | TA: Typical Angina"
            ),
        )
        resting_ecg = st.selectbox(
            "Resting ECG Results", options=["Normal", "ST", "LVH"]
        )
        exercise_angina = st.selectbox("Exercise-Induced Angina", options=["N", "Y"])
        oldpeak = st.number_input(
            "Oldpeak (ST depression)",
            min_value=-5.0,
            max_value=10.0,
            value=0.0,
            step=0.1,
        )
        st_slope = st.selectbox(
            "ST Slope", options=["Up", "Flat", "Down"]
        )

    submitted = st.form_submit_button("Predict Risk", use_container_width=True)

# 4. Preprocess Input & Predict
if submitted:
    # Create raw single-row DataFrame matching original dataset structure
    raw_input = pd.DataFrame(
        [
            {
                "Age": age,
                "Sex": sex,
                "ChestPainType": chest_pain,
                "RestingBP": resting_bp,
                "Cholesterol": cholesterol,
                "FastingBS": fasting_bs,
                "RestingECG": resting_ecg,
                "MaxHR": max_hr,
                "ExerciseAngina": exercise_angina,
                "Oldpeak": oldpeak,
                "ST_Slope": st_slope,
            }
        ]
    )

    # One-hot encode and align strictly with SVC_Columns.pkl
    encoded_input = pd.get_dummies(raw_input)
    aligned_input = encoded_input.reindex(columns=expected_columns, fill_value=0)

    # Scale features using the saved StandardScaler
    scaled_input = scaler.transform(aligned_input)

    # Make prediction
    prediction = model.predict(scaled_input)[0]

    st.divider()
    if prediction == 1:
        st.error(
            "⚠️ **High Risk Detected (Class 1):** The model predicts a high"
            " likelihood of heart disease."
        )
    else:
        st.success(
            "✅ **Low Risk Detected (Class 0):** The model predicts a low"
            " likelihood of heart disease."
        )

    st.caption(
        "Disclaimer: This tool is built for educational and demonstration"
        " purposes only and should not replace professional medical advice."
    )