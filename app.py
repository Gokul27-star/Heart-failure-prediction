import streamlit as st
import pickle
import numpy as np

# Load model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

st.title("Heart Failure Prediction App")
st.write("Enter the following health parameters:")

age = st.number_input('Age', 1, 120)
sex = st.selectbox('Sex', [0, 1])  # 0 = female, 1 = male
cp = st.selectbox('Chest Pain Type (0-3)', [0, 1, 2, 3])
trestbps = st.number_input('Resting Blood Pressure', 50, 200)
chol = st.number_input('Cholesterol', 100, 600)
fbs = st.selectbox('Fasting Blood Sugar > 120 mg/dl (1 = true; 0 = false)', [0, 1])
restecg = st.selectbox('Resting ECG (0-2)', [0, 1, 2])
thalach = st.number_input('Max Heart Rate Achieved', 60, 220)
exang = st.selectbox('Exercise Induced Angina (1 = yes; 0 = no)', [0, 1])
oldpeak = st.number_input('ST depression induced', 0.0, 10.0, step=0.1)
slope = st.selectbox('Slope of peak exercise ST segment', [0, 1, 2])
ca = st.selectbox('Number of major vessels (0-3)', [0, 1, 2, 3])
thal = st.selectbox('Thal (0 = normal; 1 = fixed defect; 2 = reversible defect)', [0, 1, 2])

if st.button('Predict'):
    input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                            thalach, exang, oldpeak, slope, ca, thal]])
    prediction = model.predict(input_data)
    if prediction[0] == 1:
        st.error('High risk of Heart Disease!')
    else:
        st.success('Low risk of Heart Disease.')
