import streamlit as st
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# Load artifacts relative to this script, not the shell's current directory.
st.set_page_config(page_title="Medical Insurance Cost Prediction", page_icon="🏥", layout="centered")
APP_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():
    names = ["Medical_Insurance_Cost_Prediction.pkl", "Scaler.pkl", "Model_Columns.pkl"]
    missing = [name for name in names if not (APP_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing model artifact(s): " + ", ".join(missing))
    return (
        joblib.load(APP_DIR / names[0]),
        joblib.load(APP_DIR / names[1]),
        list(joblib.load(APP_DIR / names[2])),
    )

try:
    model, scaler, model_columns = load_artifacts()
except Exception as exc:
    st.error("The medical-insurance model artifacts could not be loaded.")
    st.exception(exc)
    st.stop()

# UI set up. 

st.title("🏥 **Medical Insurance Cost Prediction**")

st.write("Enter the Details Below to get an Estimate of the Medical Insurance Cost:")
st.info("This is an educational estimate, not a medical recommendation or an insurer-issued quote.")

# User input fields.
Age = st.number_input("Age", min_value = 0, max_value = 120)
Sex = st.selectbox("Sex", options = ["male", "female"])
Bmi = st.number_input("BMI", min_value = 0.0, max_value = 50.0)
Children = st.number_input("Number of Children", min_value = 0, max_value = 10)
Smoker = st.selectbox("Smoker", options = ["yes", "no"])
Region = st.selectbox("Region", options = ["northeast", "northwest", "southeast", "southwest"])

# Prepare the input data for prediction.
if st.button("Predict"):
    # Create a DataFrame for the input data.
    input_data = pd.DataFrame([{
        "age": Age,
        "sex": Sex,
        "bmi": Bmi,
        "children": Children,
        "smoker": Smoker,
        "region": Region
    }])

# Replicate the one-hot encoding (get_dummies) for the categorical variables.
    input_encoded = pd.get_dummies(input_data)

# Align with model columns. 
    input_final = input_encoded.reindex(columns = model_columns, fill_value = 0)

# Scale the input data.
    input_scaled = scaler.transform(input_final)

# Predict the insurance cost.
    predicted_cost = np.asarray(model.predict(input_scaled)).reshape(-1)
    if predicted_cost.size == 0 or not np.isfinite(predicted_cost[0]):
        st.error("The model returned an invalid cost estimate.")
        st.stop()

# Display the predicted cost.
    st.subheader("Estimated Medical Insurance Cost:")
    st.write(f"${predicted_cost[0]:,.2f}")
