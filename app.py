# -*- coding: utf-8 -*-
"""
Streamlit Multiple Disease Prediction System
"""

import numpy as np
import pickle
import streamlit as st
from streamlit_option_menu import option_menu

# -------------------
# Load models & scalers
# -------------------
# Diabetes
diabetes_model = pickle.load(open('saved_files/diabetes_model.sav', 'rb'))
diabetes_scaler = pickle.load(open('saved_files/diabetes_scaler.sav', 'rb'))

# Heart Disease
heart_disease_model = pickle.load(open('saved_files/heart_model.sav', 'rb'))

# Parkinson’s
parkinsons_model = pickle.load(open('saved_files/parkinson_model.sav', 'rb'))
parkinsons_scaler = pickle.load(open('saved_files/parkinson_scaler.sav', 'rb'))

# -------------------
# Sidebar Navigation
# -------------------
with st.sidebar:
    selected = option_menu(
        'Multiple Disease Prediction System',
        ['Diabetes Prediction', 'Heart Disease Prediction', "Parkinson's Prediction"],
        icons=['activity','heart','person'],
        default_index=0
    )

# -------------------
# Diabetes Prediction
# -------------------
if selected == 'Diabetes Prediction':
    st.title('🩸 Diabetes Prediction using ML')

    Pregnancies = st.number_input('Number of Pregnancies', min_value=0)
    Glucose = st.number_input('Glucose Level', min_value=0)
    BloodPressure = st.number_input('Blood Pressure value', min_value=0)
    SkinThickness = st.number_input('Skin Thickness value', min_value=0)
    Insulin = st.number_input('Insulin Level', min_value=0)
    BMI = st.number_input('BMI value', min_value=0.0)
    DiabetesPedigreeFunction = st.number_input('Diabetes Pedigree Function value', min_value=0.0)
    Age = st.number_input('Age of the Person', min_value=0)

    if st.button('Diabetes Test Result'):
        user_input = np.array([[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin,
                                BMI, DiabetesPedigreeFunction, Age]])
        std_data = diabetes_scaler.transform(user_input)
        diab_prediction = diabetes_model.predict(std_data)

        st.success('✅ The person is diabetic' if diab_prediction[0] == 1 else '✅ The person is not diabetic')

# -------------------
# Heart Disease Prediction
# -------------------
if selected == 'Heart Disease Prediction':
    st.title('❤️ Heart Disease Prediction using ML')

    age = st.number_input('Age', min_value=0)
    sex = st.number_input('Sex (1 = Male, 0 = Female)', min_value=0, max_value=1)
    cp = st.number_input('Chest Pain type (0-3)', min_value=0, max_value=3)
    trestbps = st.number_input('Resting Blood Pressure', min_value=0)
    chol = st.number_input('Serum Cholesterol in mg/dl', min_value=0)
    fbs = st.number_input('Fasting Blood Sugar > 120 mg/dl (1 = True, 0 = False)', min_value=0, max_value=1)
    restecg = st.number_input('Resting Electrocardiographic results (0-2)', min_value=0, max_value=2)
    thalach = st.number_input('Maximum Heart Rate achieved', min_value=0)
    exang = st.number_input('Exercise Induced Angina (1 = Yes, 0 = No)', min_value=0, max_value=1)
    oldpeak = st.number_input('ST depression induced by exercise', min_value=0.0)
    slope = st.number_input('Slope of the peak exercise ST segment (0-2)', min_value=0, max_value=2)
    ca = st.number_input('Number of major vessels (0-3)', min_value=0, max_value=3)
    thal = st.number_input('Thal (0 = normal, 1 = fixed defect, 2 = reversible defect)', min_value=0, max_value=2)

    if st.button('Heart Disease Test Result'):
        user_input = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                               thalach, exang, oldpeak, slope, ca, thal]])
        heart_prediction = heart_disease_model.predict(user_input)

        st.success('✅ The person has heart disease' if heart_prediction[0] == 1 else '✅ The person does not have heart disease')

# -------------------
# Parkinson’s Prediction
# -------------------
if selected == "Parkinson's Prediction":
    st.title("🧠 Parkinson's Disease Prediction using ML")

    # 22 inputs
    inputs = []
    col1, col2 = st.columns(2)
    with col1:
        fo = st.number_input('MDVP:Fo(Hz)')
        fhi = st.number_input('MDVP:Fhi(Hz)')
        flo = st.number_input('MDVP:Flo(Hz)')
        Jitter_percent = st.number_input('MDVP:Jitter(%)')
        Jitter_Abs = st.number_input('MDVP:Jitter(Abs)')
        RAP = st.number_input('MDVP:RAP')
        PPQ = st.number_input('MDVP:PPQ')
        DDP = st.number_input('Jitter:DDP')
        Shimmer = st.number_input('MDVP:Shimmer')
        Shimmer_dB = st.number_input('MDVP:Shimmer(dB)')
        APQ3 = st.number_input('Shimmer:APQ3')
    with col2:
        APQ5 = st.number_input('Shimmer:APQ5')
        APQ = st.number_input('MDVP:APQ')
        DDA = st.number_input('Shimmer:DDA')
        NHR = st.number_input('NHR')
        HNR = st.number_input('HNR')
        RPDE = st.number_input('RPDE')
        DFA = st.number_input('DFA')
        spread1 = st.number_input('spread1')
        spread2 = st.number_input('spread2')
        D2 = st.number_input('D2')
        PPE = st.number_input('PPE')

    if st.button("Parkinson's Test Result"):
        user_input = np.array([[fo, fhi, flo, Jitter_percent, Jitter_Abs,
                               RAP, PPQ, DDP, Shimmer, Shimmer_dB, APQ3,
                               APQ5, APQ, DDA, NHR, HNR, RPDE, DFA,
                               spread1, spread2, D2, PPE]])
        std_data = parkinsons_scaler.transform(user_input)
        parkinsons_prediction = parkinsons_model.predict(std_data)

        st.success("✅ The person has Parkinson's disease" if parkinsons_prediction[0] == 1 else "✅ The person does not have Parkinson's disease")
