import streamlit as st
import pandas as pd
import joblib

model = joblib.load('risk_model.pkl')
st.title("Healthcare Risk Prediction Model")
age = st.number_input("Age", min_value=0)
length_of_stay = st.number_input("Length of Stay (days)", min_value=0)
treatment_cost = st.number_input("Treatment Cost", min_value=0.0)
if st.button("Predict Outcome"):
    input_data = pd.DataFrame({
        'Age': [age],
        'LengthOfStay': [length_of_stay],
        'TreatmentCost': [treatment_cost]
    })
    prediction = model.predict(input_data)
    probabilities = model.predict_proba(input_data)[0]
    st.write(f"Risk Prediction:{'High Risk' if prediction[0]==1 else 'Low Risk' if prediction[0]==0 else 'Complicated'}")
    st.write(f"Risk Probabilities: Low Risk: {probabilities[0]:.2f}, Complicated: {probabilities[2]:.2f}, Deceased: {probabilities[1]:.2f}")
