import streamlit as st
import pickle
import numpy as np
import pandas as pd

# -----------------------------
# Load trained model
# -----------------------------
model = pickle.load(open("model.pkl", "rb"))

# -----------------------------
# App Title
# -----------------------------
st.set_page_config(page_title="Titanic Survival Prediction")
st.title("🚢 Titanic Survival Prediction App")
st.write("Fill passenger details and predict survival")

# -----------------------------
# User Inputs
# -----------------------------
passenger_id = st.number_input("Passenger ID", min_value=1, step=1)
pclass = st.selectbox("Passenger Class", [1, 2, 3])
age = st.number_input("Age", min_value=0, max_value=100, value=30)
sibsp = st.number_input("Siblings / Spouses", min_value=0, value=0)
parch = st.number_input("Parents / Children", min_value=0, value=0)
fare = st.number_input("Fare", min_value=0.0, value=32.0)

sex = st.selectbox("Sex", ["Male", "Female"])
embarked = st.selectbox("Embarked", ["S", "C", "Q"])

# -----------------------------
# Encoding (SAME as training)
# -----------------------------

sex_male = 1 if sex == "Male" else 0
embarked_c = 1 if embarked == "C" else 0
embarked_q = 1 if embarked == "Q" else 0
embarked_s = 1 if embarked == "S" else 0

# -----------------------------
# Predict Button
# -----------------------------
input_dict = {
    'PassengerId': passenger_id,
    'Pclass': pclass,
    'Age': age,
    'SibSp': sibsp,
    'Parch': parch,
    'Fare': fare,
    'Sex_male': sex_male,
    'Embarked_Q': embarked_q,
    'Embarked_S': embarked_s
}

if st.button("Predict Survival"):


    input_df = pd.DataFrame([input_dict])
    input_df = input_df[model.feature_names_in_]

    prediction = model.predict(input_df)
    prob = model.predict_proba(input_df)

    st.write("Survival Probability:", prob[0][1])
    st.write("Not Survive Probability:", prob[0][0])

    if prediction[0] == 1:
        st.success("✅ Passenger Survived")
    else:
        st.error("❌ Passenger Did NOT Survive")
