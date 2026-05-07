import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings("ignore")
import sklearn
import logging
logging.getLogger("sklearn").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")


# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Liver Disease Predictor",
    page_icon="🫁",
    layout="wide",
)

# ─────────────────────────────────────────────
# Label map — exact class names from dataset
# ─────────────────────────────────────────────
LABEL_MAP = {
    "Healthy Liver":                    ("✅ Healthy Liver",                  "success"),
    "Fatty Liver Disease (NAFLD)":      ("🟡 Fatty Liver Disease (NAFLD)",    "warning"),
    "Alcoholic Liver Disease":          ("🟠 Alcoholic Liver Disease",         "warning"),
    "General Liver Disease Severity":   ("🔴 General Liver Disease Severity", "error"),
    "Liver Cirrhosis Risk":             ("🚨 Liver Cirrhosis Risk",            "error"),
}

# ─────────────────────────────────────────────
# Categorical options — exact values from dataset
# ─────────────────────────────────────────────
OPTIONS = {
    "Gender":               ["Female", "Male"],
    "Occupation":           ["Business", "Farmer", "Healthcare Worker", "Housewife",
                             "Laborer", "Office Worker", "Retired", "Student"],
    "Obesity_Class":        ["Normal", "Overweight", "Underweight",
                             "Obesity I", "Obesity II", "Obesity III"],
    "Diet_Quality":         ["Average", "Healthy", "Poor"],
    "Physical_Activity":    ["Sedentary", "Low", "Moderate", "High"],
    "Smoking_Status":       ["Never", "Former", "Current"],
    "Alcohol_Consumption":  ["None", "Low", "Moderate", "High"],
    "Medication_History":   ["None", "Diabetes Medication", "Hepatotoxic Drugs",
                             "Hypertension Medication", "Steroids"],
    "Source":               ["AIIMS", "CMC Vellore", "Cleveland Clinic",
                             "Johns Hopkins Hospital", "KGMU",
                             "Massachusetts General Hospital", "Mayo Clinic",
                             "Mount Sinai Hospital", "PGIMER", "SGPGI"],
}

# ─────────────────────────────────────────────
# Model loader
# ─────────────────────────────────────────────
@st.cache_resource
def load_model(path: str):
    return joblib.load(path)

# ─────────────────────────────────────────────
# Sidebar — model loading
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Model Settings")
    model_source = st.radio("Load model from", ["Upload .pkl file", "Local path"])

    pipeline = None

    if model_source == "Upload .pkl file":
        uploaded = st.file_uploader("Upload liver_model.pkl", type=["pkl"])
        if uploaded:
            import tempfile
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name
            pipeline = load_model(tmp_path)
            st.success("Model loaded ✔")
    else:
        default_path = os.path.join(os.path.dirname(__file__), "liver_model.pkl")
        model_path = st.text_input("Path to .pkl file", value=default_path)
        if st.button("Load model"):
            if os.path.exists(model_path):
                pipeline = load_model(model_path)
                st.success("Model loaded ✔")
            else:
                st.error("File not found.")

    st.divider()
    st.caption("Trained on: Training_Liver_Disease_Dataset.csv\n\n30,000 records · 5 classes")

# ─────────────────────────────────────────────
# Main header
# ─────────────────────────────────────────────
st.title("🫁 Liver Disease Prediction")
st.markdown("Fill in the patient details below, then click **Predict**.")
st.divider()

# ─────────────────────────────────────────────
# Section 1: Demographics
# ─────────────────────────────────────────────
st.subheader("👤 Demographics")
c1, c2, c3, c4 = st.columns(4)
age        = c1.number_input("Age", min_value=18, max_value=85, value=45, step=1)

gender     = c2.selectbox("Gender", OPTIONS["Gender"])
gender_mapping = {"Female": 0, "Male": 1}
gender = gender_mapping.get(gender, 2)

occupation = c3.selectbox("Occupation", OPTIONS["Occupation"])
occupation_mapping = {"Business": 0, "Farmer": 1, "Healthcare Worker": 2, "Housewife": 3,
                      "Laborer": 4, "Office Worker": 5, "Retired": 6, "Student": 7}
occupation = occupation_mapping.get(occupation, 8)


source     = c4.selectbox("Hospital / Source", OPTIONS["Source"])
source_mapping = {"AIIMS": 0, "CMC Vellore": 1, "Cleveland Clinic": 2, "Johns Hopkins Hospital": 3, "KGMU": 4,
                  "Massachusetts General Hospital": 5, "Mayo Clinic": 6, "Mount Sinai Hospital": 7, "PGIMER": 8, "SGPGI": 9}
source = source_mapping.get(source, 10)

st.divider()

# ─────────────────────────────────────────────
# Section 2: Physical Metrics
# ─────────────────────────────────────────────
st.subheader("📏 Physical Metrics")
c1, c2, c3, c4 = st.columns(4)
bmi        = c1.number_input("BMI", min_value=16.0, max_value=45.0, value=26.0, step=0.1, format="%.1f")

obesity_cls= c2.selectbox("Obesity Class", OPTIONS["Obesity_Class"])
obesity_cls_mapping = {"Normal": 0, "Overweight": 1, "Underweight": 2, "Obesity I": 3, "Obesity II": 4, "Obesity III": 5}
obesity_cls = obesity_cls_mapping.get(obesity_cls, 6)

waist      = c3.number_input("Waist Circumference (cm)", min_value=60.0, max_value=130.0, value=90.0, step=0.1, format="%.1f")
sleep      = c4.number_input("Sleep Hours", min_value=4.0, max_value=10.0, value=7.0, step=0.1, format="%.1f")

st.divider()

# ─────────────────────────────────────────────
# Section 3: Lifestyle & History
# ─────────────────────────────────────────────
st.subheader("🚬 Lifestyle & History")
c1, c2, c3, c4, c5 = st.columns(5)
diet_qual  = c1.selectbox("Diet Quality", OPTIONS["Diet_Quality"])
diet_qual_mapping = {"Average": 0, "Healthy": 1, "Poor": 2}
diet_qual = diet_qual_mapping.get(diet_qual, 3)
phys_act   = c2.selectbox("Physical Activity", OPTIONS["Physical_Activity"])
phys_act_mapping = {"Sedentary": 0, "Low": 1, "Moderate": 2, "High": 3}
phys_act = phys_act_mapping.get(phys_act, 4)
smoking    = c3.selectbox("Smoking Status", OPTIONS["Smoking_Status"])
smoking_mapping = {"Never": 0, "Former": 1, "Current": 2}
smoking = smoking_mapping.get(smoking, 3)
alcohol    = c4.selectbox("Alcohol Consumption", OPTIONS["Alcohol_Consumption"])
alcohol_mapping = {"None": 0, "Low": 1, "Moderate": 2, "High": 3}
alcohol = alcohol_mapping.get(alcohol, 4)
medication = c5.selectbox("Medication History", OPTIONS["Medication_History"])
medication_mapping = {"None": 0, "Diabetes Medication": 1, "Hepatotoxic Drugs": 2,
                      "Hypertension Medication": 3, "Steroids": 4}
medication = medication_mapping.get(medication, 5)  
st.divider()

# ─────────────────────────────────────────────
# Section 4: Symptoms
# ─────────────────────────────────────────────
st.subheader("🩺 Symptoms")
sc1, sc2, sc3, sc4 = st.columns(4)
sym_fatigue    = int(sc1.checkbox("Fatigue"))
sym_jaundice   = int(sc2.checkbox("Jaundice"))
sym_abd_pain   = int(sc3.checkbox("Abdominal Pain"))
sym_itching    = int(sc4.checkbox("Itching"))

sc5, sc6, sc7, _ = st.columns(4)
sym_ascites    = int(sc5.checkbox("Ascites"))
sym_dark_urine = int(sc6.checkbox("Dark Urine"))
sym_weight_loss= int(sc7.checkbox("Weight Loss"))

st.divider()

# ─────────────────────────────────────────────
# Section 5: Comorbidities
# ─────────────────────────────────────────────
st.subheader("🏥 Comorbidities")
cc1, cc2, cc3, _ = st.columns(4)
comorb_diabetes = int(cc1.checkbox("Diabetes"))
comorb_hypert   = int(cc2.checkbox("Hypertension"))
comorb_genetic  = int(cc3.checkbox("Genetic History"))

st.divider()

# ─────────────────────────────────────────────
# Section 6: Lab Results
# ─────────────────────────────────────────────
st.subheader("🧪 Lab Results")
l1, l2, l3, l4 = st.columns(4)
alt       = l1.number_input("ALT (IU/L)",              min_value=10.0, max_value=120.0, value=35.0,  step=0.1, format="%.2f")
ast       = l2.number_input("AST (IU/L)",              min_value=10.0, max_value=156.0, value=35.0,  step=0.1, format="%.2f")
bilirubin = l3.number_input("Bilirubin (mg/dL)",       min_value=0.2,  max_value=4.5,   value=1.0,   step=0.1, format="%.2f")
albumin   = l4.number_input("Albumin (g/dL)",          min_value=2.5,  max_value=5.0,   value=4.0,   step=0.1, format="%.2f")

l5, l6, l7, l8 = st.columns(4)
platelets = l5.number_input("Platelets (×10³/µL)",     min_value=10.0, max_value=420.0, value=250.0, step=1.0,  format="%.1f")
alk_phos  = l6.number_input("Alk. Phosphatase (IU/L)", min_value=50.0, max_value=150.0, value=90.0,  step=1.0,  format="%.1f")
ggt       = l7.number_input("GGT (IU/L)",              min_value=10.0, max_value=270.0, value=40.0,  step=1.0,  format="%.1f")
triglyc   = l8.number_input("Triglycerides (mg/dL)",   min_value=60.0, max_value=450.0, value=160.0, step=1.0,  format="%.1f")

l9, _, _, _ = st.columns(4)
inr = l9.number_input("INR", min_value=0.8, max_value=2.64, value=1.1, step=0.01, format="%.2f")

st.divider()

# ─────────────────────────────────────────────
# Build input DataFrame
# (column order matches training data exactly)
# ─────────────────────────────────────────────
def build_input_df():
    return pd.DataFrame([{
        "Age":                    age,
        "Gender":                 gender,
        "Occupation":             occupation,
        "BMI":                    bmi,
        "Obesity_Class":          obesity_cls,
        "Waist_Circumference":    waist,
        "Diet_Quality":           diet_qual,
        "Physical_Activity":      phys_act,
        "Sleep_Hours":            sleep,
        "Smoking_Status":         smoking,
        "Alcohol_Consumption":    alcohol,
        "Sym_Fatigue":            sym_fatigue,
        "Sym_Jaundice":           sym_jaundice,
        "Sym_Abdominal_Pain":     sym_abd_pain,
        "Sym_Itching":            sym_itching,
        "Sym_Ascites":            sym_ascites,
        "Sym_Dark_Urine":         sym_dark_urine,
        "Sym_Weight_Loss":        sym_weight_loss,
        "Comorb_Diabetes":        comorb_diabetes,
        "Comorb_Hypertension":    comorb_hypert,
        "Comorb_Genetic_History": comorb_genetic,
        "ALT":                    alt,
        "AST":                    ast,
        "Bilirubin":              bilirubin,
        "Albumin":                albumin,
        "Platelets":              platelets,
        "Alk_Phosphatase":        alk_phos,
        "GGT":                    ggt,
        "Triglycerides":          triglyc,
        "INR":                    inr,
        "Medication_History":     medication,
        "Source":                 source,
    }])

# ─────────────────────────────────────────────
# Predict button
# ─────────────────────────────────────────────
if st.button("🔍 Predict", type="primary", use_container_width=True):
    if pipeline is None:
        st.warning("⚠️ Please load a model first using the sidebar.")
    else:
        input_df = build_input_df()

        with st.spinner("Running prediction…"):
            prediction    = pipeline.predict(input_df)[0]
            probabilities = pipeline.predict_proba(input_df)[0]
            classes       = pipeline.classes_

        label, severity = LABEL_MAP.get(prediction, (str(prediction), "info"))
        label_mapping = {1: "Healthy Liver", 2: "Fatty Liver Disease (NAFLD)", 3: "Alcoholic Liver Disease",
                         4: "General Liver Disease Severity", 5: "Liver Cirrhosis Risk"}
        if prediction in label_mapping:
            label = label_mapping[prediction]   


        st.subheader("🎯 Prediction Result")
        getattr(st, severity)(f"**{label}**")

        # Probability bar chart
        st.subheader("📊 Class Probabilities")
        prob_df = pd.DataFrame({
            "Class":       [label_mapping.get(c, c) for c in classes],
            "Probability": probabilities,
        }).set_index("Class").sort_values("Probability", ascending=False)

        st.bar_chart(prob_df)

        # Probability table
        prob_df["Probability %"] = prob_df["Probability"].map("{:.2%}".format)
        st.dataframe(prob_df[["Probability %"]], use_container_width=True)

        # Input summary expander
        with st.expander("🔎 View Input Summary"):
            st.dataframe(
                build_input_df().T.rename(columns={0: "Value"}),
                use_container_width=True,
            )

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.divider()
st.caption(
    "⚠️ This tool is for **educational and research purposes only** "
    "and is not a substitute for professional medical advice."
)
