import random
import json
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import Optional

# 1. Initialize FastAPI app
app = FastAPI(
    title="Medical Disease Risk AI Backend",
    description="FastAPI backend utilizing a trained pipeline to predict and explain disease risk classifications.",
    version="1.0.0"
)

# 2. Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins for local prototyping
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Load ML pipeline and metadata
try:
    pipeline = joblib.load('disease_model_pipeline.joblib')
    with open('metadata.json', 'r') as f:
        metadata = json.load(f)
except Exception as e:
    print(f"Error loading model artifacts: {e}")
    pipeline = None
    metadata = {}

# 4. Define Request Validation Schemas with realistic physiological limits
class PatientDataRequest(BaseModel):
    age: Optional[float] = Field(None, ge=18, le=90, description="Patient age (18-90)")
    gender: Optional[str] = Field(None, pattern="^(Male|Female)$", description="Gender (Male or Female)")
    bmi: Optional[float] = Field(None, ge=15.0, le=45.0, description="Body Mass Index (15.0 - 45.0)")
    glucose_level: Optional[float] = Field(None, ge=60.0, le=350.0, description="Glucose level in mg/dL (60 - 350)")
    blood_pressure_systolic: Optional[int] = Field(None, ge=80, le=210, description="Systolic Blood Pressure (80 - 210)")
    blood_pressure_diastolic: Optional[int] = Field(None, ge=50, le=130, description="Diastolic Blood Pressure (50 - 130)")
    cholesterol_total: Optional[int] = Field(None, ge=100, le=400, description="Total Cholesterol level (100 - 400)")
    hemoglobin_a1c: Optional[float] = Field(None, ge=4.0, le=15.0, description="Hemoglobin A1c percentage (4.0 - 15.0)")
    wbc_count: Optional[float] = Field(None, ge=2.0, le=20.0, description="White Blood Cell Count (2.0 - 20.0)")
    fatigue_level: Optional[int] = Field(None, ge=0, le=3, description="Fatigue intensity flag (0 to 3)")
    frequent_urination: Optional[int] = Field(None, ge=0, le=1, description="Frequent urination flag (0/1)")
    unexplained_weight_loss: Optional[int] = Field(None, ge=0, le=1, description="Unexplained weight loss flag (0/1)")
    chest_discomfort: Optional[int] = Field(None, ge=0, le=1, description="Chest discomfort flag (0/1)")
    blurred_vision: Optional[int] = Field(None, ge=0, le=1, description="Blurred vision flag (0/1)")

# Mapping for disease labels
DISEASE_MAPPING = {
    0: "Healthy / Low Risk",
    1: "Type 2 Diabetes",
    2: "Hypertension / Cardiovascular Risk"
}

# Standard medical disclaimer
MEDICAL_DISCLAIMER = (
    "This AI screening application is an educational prototype and research simulation. "
    "It does not constitute a clinical medical diagnosis or healthcare decision support tool. "
    "Always consult with a qualified medical professional for any healthcare advice."
)

# 5. POST /predict endpoint
@app.post("/predict")
def predict_risk(patient: PatientDataRequest):
    if pipeline is None:
        raise HTTPException(status_code=500, detail="Model pipeline is not loaded on server.")

    # Convert Pydantic request to a single-row DataFrame matching training format
    input_dict = patient.dict()
    input_df = pd.DataFrame([input_dict])

    # Get predictions and probabilities
    try:
        prediction_idx = int(pipeline.predict(input_df)[0])
        probabilities = pipeline.predict_proba(input_df)[0]
        confidence = float(probabilities[prediction_idx]) * 100
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Pipeline processing error: {str(e)}")

    predicted_disease = DISEASE_MAPPING.get(prediction_idx, "Unknown")

    # Risk tier determination based on primary classification & probability
    if prediction_idx == 0:
        risk_tier = "Low"
    elif confidence < 75:
        risk_tier = "Moderate"
    else:
        risk_tier = "High"

    # Extract patient-specific top 3 contributing factors:
    # We construct individual contribution weights based on standard model importances
    # but weighted by how 'elevated' (or present) the patient's individual features are.
    raw_importances = metadata.get("feature_importances", {})
    preprocessor = pipeline.named_steps['preprocessor']

    # Transform patient record locally to check values
    transformed_patient = preprocessor.transform(input_df)[0]
    feature_names = metadata.get("feature_names", [])

    impact_scores = {}
    for name, val in zip(feature_names, transformed_patient):
        importance = raw_importances.get(name, 0.01)
        # Multiply absolute standard scalar/one-hot value by raw model feature importance
        impact_scores[name] = abs(val) * importance

    top_factors = sorted(impact_scores.items(), key=lambda x: x[1], reverse=True)[:3]
    contributing_factors = [
        {"factor": f[0].replace("__", " "), "impact_score": round(f[1], 4)}
        for f in top_factors
    ]

    return {
        "predicted_class": predicted_disease,
        "prediction_index": prediction_idx,
        "confidence_score": round(confidence, 2),
        "risk_tier": risk_tier,
        "top_3_contributing_factors": contributing_factors,
        "medical_disclaimer": MEDICAL_DISCLAIMER
    }

# 6. GET /model-metrics endpoint
@app.get("/model-metrics")
def get_metrics():
    if not metadata:
        raise HTTPException(status_code=500, detail="Model metadata is not loaded.")
    return {
        "best_model_architecture": metadata.get("best_model", "Unknown"),
        "evaluation_metrics_on_test_split": metadata.get("evaluation_metrics", {})
    }

# 7. GET /sample-patient endpoint for rapid testing
@app.get("/sample-patient")
def get_sample_patient():
    # Randomly decides a scenario profile (0: healthy, 1: diabetic, 2: hypertension)
    scenario = random.choice([0, 1, 2])

    if scenario == 0:  # Healthy Profile
        sample = {
            "age": round(random.uniform(20, 50)),
            "gender": random.choice(["Male", "Female"]),
            "bmi": round(random.uniform(18.5, 24.9), 1),
            "glucose_level": round(random.uniform(70, 99), 1),
            "blood_pressure_systolic": round(random.uniform(90, 119)),
            "blood_pressure_diastolic": round(random.uniform(60, 79)),
            "cholesterol_total": round(random.uniform(120, 199)),
            "hemoglobin_a1c": round(random.uniform(4.5, 5.6), 1),
            "wbc_count": round(random.uniform(4.5, 10.0), 2),
            "fatigue_level": random.choice([0, 1]),
            "frequent_urination": 0,
            "unexplained_weight_loss": 0,
            "chest_discomfort": 0,
            "blurred_vision": 0
        }
    elif scenario == 1:  # Diabetic Profile
        sample = {
            "age": round(random.uniform(45, 80)),
            "gender": random.choice(["Male", "Female"]),
            "bmi": round(random.uniform(28.0, 42.0), 1),
            "glucose_level": round(random.uniform(140, 260), 1),
            "blood_pressure_systolic": round(random.uniform(115, 145)),
            "blood_pressure_diastolic": round(random.uniform(75, 95)),
            "cholesterol_total": round(random.uniform(160, 240)),
            "hemoglobin_a1c": round(random.uniform(6.5, 11.5), 1),
            "wbc_count": round(random.uniform(5.0, 11.5), 2),
            "fatigue_level": random.choice([2, 3]),
            "frequent_urination": 1,
            "unexplained_weight_loss": random.choice([0, 1]),
            "chest_discomfort": 0,
            "blurred_vision": random.choice([0, 1])
        }
    else:  # Cardiac Risk Profile
        sample = {
            "age": round(random.uniform(55, 89)),
            "gender": random.choice(["Male", "Female"]),
            "bmi": round(random.uniform(26.0, 39.0), 1),
            "glucose_level": round(random.uniform(95, 130), 1),
            "blood_pressure_systolic": round(random.uniform(140, 195)),
            "blood_pressure_diastolic": round(random.uniform(90, 115)),
            "cholesterol_total": round(random.uniform(240, 350)),
            "hemoglobin_a1c": round(random.uniform(5.2, 6.2), 1),
            "wbc_count": round(random.uniform(6.0, 12.0), 2),
            "fatigue_level": random.choice([1, 2]),
            "frequent_urination": 0,
            "unexplained_weight_loss": 0,
            "chest_discomfort": 1,
            "blurred_vision": 0
        }

    # Simulate realistic random missing values (1 in 15 features missing)
    keys = list(sample.keys())
    if random.random() < 0.4: # 40% chance of a missing feature in testing generator
        key_to_remove = random.choice(keys)
        if key_to_remove != "gender":  # Keep categorical strings populated for ease of testing
            sample[key_to_remove] = None

    return sample
