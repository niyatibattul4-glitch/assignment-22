import streamlit as st
import pandas as pd
import joblib

model = joblib.load("heart.pkl")
columns = joblib.load("columns.pkl")

st.title("heart diseases predicion")
st.write("enter patient details to predict heart diseases")

Age = st.number_input("Age",
                      min_value=1, 
                      max_value=120, 
                      value=50)

Sex = st.selectbox("Sex",
                   ["M",
                    "F"])

ChestPainType = st.selectbox("ChestPainType",
                         ["ATA",
                          "NAP",
                          "ASY",
                          "TA"])

RestingBP = st.number_input("RestingBP",
                           min_value = 0,
                           value = 140)

Cholesterol = st.number_input("Cholesterol",
                              min_value = 0,
                              value = 200)

FastingBS = st.selectbox("FastingBS",
                         [0, 
                          1])

RestingECG = st.selectbox("RestingECG",
                          ["Normal",
                          "ST"])

MaxHR = st.number_input("MaxHR",
                        min_value = 0,
                        value = 100)

ExerciseAngina = st.selectbox("ExerciseAngina",
                              ["Y", 
                               "N"])

Oldpeak = st.number_input("Oldpeak",
                          min_value = 0.0,
                          value = 1.0)

ST_Slope = st.selectbox("ST_Slope",
                        ["up", 
                        "down", 
                        "flat"])

if st.button("Predict"):
    input_data = pd.DataFrame({
        "Age" : [Age],
        "sex" : [Sex],
        "ChestPainType" : [ChestPainType],
        "RestingBP" : [RestingBP],
        "Cholesterol" : [Cholesterol],
        "FastingBS" : [FastingBS],
        "RestingECG" : [RestingECG],
        "MaxHR" : [MaxHR],
        "ExerciseAngina" : [ExerciseAngina],
        "Oldpeak" : [Oldpeak],
        "ST_Slope" : [ST_Slope]
    })


    input_encoded = pd.get_dummies(input_data, drop_first=False)

    input_encoded = input_encoded.reindex(columns = columns, fill_value = 0)

    prediction = model.predict(input_encoded)

    if prediction[0] == 1:
        st.error("Heart diesease detected ")
    else:
        st.success("No heart diesease detected")