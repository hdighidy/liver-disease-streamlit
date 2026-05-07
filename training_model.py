# ============================================================
# Liver Disease Prediction Model Training Pipeline
# Compatible with your Streamlit application
# ============================================================

import pandas as pd
import numpy as np
import joblib

# Sklearn
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, accuracy_score

# Model
from sklearn.ensemble import RandomForestClassifier

# ============================================================
# Load Dataset
# ============================================================

df = pd.read_csv("Training_Liver_Disease_Dataset.csv")

# ============================================================
# Target Column
# ============================================================

TARGET = "Target"
X = df.drop(columns=[TARGET])
y = df[TARGET]

# ============================================================
# Feature Groups
# ============================================================

categorical_features = [
    "Gender",
    "Occupation",
    "Obesity_Class",
    "Diet_Quality",
    "Physical_Activity",
    "Smoking_Status",
    "Alcohol_Consumption",
    "Medication_History",
    "Source"
]

numerical_features = [
    "Age",
    "BMI",
    "Waist_Circumference",
    "Sleep_Hours",
    "Sym_Fatigue",
    "Sym_Jaundice",
    "Sym_Abdominal_Pain",
    "Sym_Itching",
    "Sym_Ascites",
    "Sym_Dark_Urine",
    "Sym_Weight_Loss",
    "Comorb_Diabetes",
    "Comorb_Hypertension",
    "Comorb_Genetic_History",
    "ALT",
    "AST",
    "Bilirubin",
    "Albumin",
    "Platelets",
    "Alk_Phosphatase",
    "GGT",
    "Triglycerides",
    "INR"
]

# ============================================================
# Preprocessing Pipelines
# ============================================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ============================================================
# Full Pipeline
# ============================================================

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

# ============================================================
# Train / Test Split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ============================================================
# Train Model
# ============================================================

print("Training model...")

pipeline.fit(X_train, y_train)

print("Training completed.")

# ============================================================
# Evaluation
# ============================================================

y_pred = pipeline.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ============================================================
# Save Model
# ============================================================

joblib.dump(pipeline, "liver_model.pkl")

print("\nModel saved as liver_model.pkl")

# ============================================================
# Save Class Labels (Optional)
# ============================================================

print("\nDetected Classes:")
print(pipeline.classes_)