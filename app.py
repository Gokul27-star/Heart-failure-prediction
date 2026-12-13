"""Heart Disease Risk Checker - a beginner-friendly Streamlit app."""
import pickle
from pathlib import Path
 
import numpy as np
import streamlit as st
 
st.set_page_config(page_title="Heart Disease Risk Checker", page_icon="❤️", layout="centered")
 
MODEL_PATH = Path(__file__).parent / "model.pkl"
EXPECTED_FEATURES = 13
 
 
@st.cache_resource
def load_model():
    """Load the trained model once, not on every click."""
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)
 
 
# ---- Plain-language labels (the number is what the model receives) ----
# IMPORTANT: confirm these codes match how YOUR training data was encoded.
SEX = {0: "Female", 1: "Male"}
CHEST_PAIN = {0: "Typical angina (classic chest pain)", 1: "Atypical angina",
              2: "Non-anginal pain", 3: "No symptoms (asymptomatic)"}
YES_NO = {0: "No", 1: "Yes"}
ECG = {0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"}
SLOPE = {0: "Upsloping", 1: "Flat", 2: "Downsloping"}
THAL = {0: "Normal", 1: "Fixed defect", 2: "Reversible defect"}
 
 
def pick(label, options, help_text):
    """A dropdown that shows words but returns the number the model needs."""
    return st.selectbox(label, list(options.keys()),
                        format_func=lambda k: options[k], help=help_text)
 
 
# ---- Page header ----
st.title("❤️ Heart Disease Risk Checker")
st.write("Fill in the details below and press **Check my risk**. "
         "If you don't know a value, ask your doctor or check a recent medical report.")
st.info("This is a student project for learning. It is **not** a medical diagnosis. "
        "Always speak to a doctor about your health.")
 
# ---- Load model safely ----
try:
    model = load_model()
except FileNotFoundError:
    st.error("The model file (model.pkl) is missing. Please add it to the project folder.")
    st.stop()
except Exception as err:
    st.error(f"The model could not be loaded: {err}")
    st.stop()
 
expected = getattr(model, "n_features_in_", EXPECTED_FEATURES)
if expected != EXPECTED_FEATURES:
    st.error(f"This form collects {EXPECTED_FEATURES} values but the model expects {expected}. "
             "The form and the model were built from different datasets.")
    st.stop()
 
# ---- Input form (pressing Enter also submits, good for keyboard users) ----
with st.form("risk_form"):
    st.subheader("About you")
    age = st.number_input("Age (years)", 1, 120, 50)
    sex = pick("Sex", SEX, "Biological sex.")
 
    st.subheader("Symptoms")
    cp = pick("Type of chest pain", CHEST_PAIN, "The kind of chest pain you experience, if any.")
    exang = pick("Chest pain during exercise?", YES_NO, "Also called exercise-induced angina.")
 
    st.subheader("Measurements")
    trestbps = st.number_input("Resting blood pressure (mm Hg)", 50, 250, 120,
                               help="The top number of a blood pressure reading, taken at rest.")
    chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200,
                           help="Total serum cholesterol from a blood test.")
    fbs = pick("Fasting blood sugar above 120 mg/dl?", YES_NO, "From a blood test after fasting.")
    thalach = st.number_input("Maximum heart rate reached (beats per minute)", 60, 220, 150,
                              help="Highest heart rate reached during an exercise test.")
 
    st.subheader("Heart test results")
    restecg = pick("Resting ECG result", ECG, "Result of an electrocardiogram taken at rest.")
    oldpeak = st.number_input("ST depression (oldpeak)", 0.0, 10.0, 0.0, step=0.1,
                              help="A value from the exercise ECG report.")
    slope = pick("Slope of the ST segment at peak exercise", SLOPE, "From the exercise ECG report.")
    ca = st.selectbox("Number of major vessels coloured by fluoroscopy", [0, 1, 2, 3],
                      help="From a heart imaging test. Choose 0 if unsure.")
    thal = pick("Thalassemia test result", THAL, "From a nuclear stress test report.")
 
    submitted = st.form_submit_button("Check my risk")
 
# ---- Result ----
if submitted:
    values = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                        thalach, exang, oldpeak, slope, ca, thal]])
    try:
        result = model.predict(values)[0]
    except Exception as err:
        st.error(f"Sorry, something went wrong while predicting: {err}")
        st.stop()
 
    st.subheader("Your result")
    if result == 1:
        st.error("⚠️ **Higher risk of heart disease detected.** "
                 "Please book a check-up with a doctor.")
    else:
        st.success("✅ **Lower risk of heart disease detected.** "
                   "Regular check-ups and a healthy lifestyle still matter.")
 
    if hasattr(model, "predict_proba"):
        chance = model.predict_proba(values)[0][1] * 100
        st.write(f"Model's estimated probability of heart disease: **{chance:.0f}%**")
 
    st.caption("Remember: this tool can be wrong. It does not replace professional medical advice.")
 
