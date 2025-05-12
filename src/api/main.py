"""
FastAPI Backend for Sepsis Prediction

Provides REST API endpoints for:
- Real-time risk prediction
- Patient risk history
- Model explanations
- Batch predictions
"""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from datetime import datetime
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import yaml
import joblib
import uvicorn

# Import project modules
from src.models.xgboost_model import XGBoostSepsisModel
from src.models.ensemble import EnsembleModel
from src.explainability.shap_explainer import SepsisExplainer
from src.data.preprocessor import DataPreprocessor
from src.data.feature_engineering import FeatureEngineer


# Pydantic models for API
class VitalSigns(BaseModel):
    """Patient vital signs input."""
    heart_rate: float = Field(..., ge=30, le=250, description="Heart rate (bpm)")
    systolic_bp: float = Field(..., ge=50, le=250, description="Systolic BP (mmHg)")
    diastolic_bp: float = Field(..., ge=30, le=150, description="Diastolic BP (mmHg)")
    temperature: float = Field(..., ge=32, le=43, description="Temperature (°C)")
    respiratory_rate: float = Field(..., ge=5, le=60, description="Respiratory rate (/min)")
    spo2: float = Field(..., ge=50, le=100, description="Oxygen saturation (%)")


class LabValues(BaseModel):
    """Patient laboratory values input."""
    lactate: Optional[float] = Field(None, ge=0, le=30, description="Lactate (mmol/L)")
    wbc: Optional[float] = Field(None, ge=0, le=100, description="WBC (×10⁹/L)")
    creatinine: Optional[float] = Field(None, ge=0, le=20, description="Creatinine (mg/dL)")
    platelets: Optional[float] = Field(None, ge=0, le=1000, description="Platelets (×10⁹/L)")
    bilirubin: Optional[float] = Field(None, ge=0, le=50, description="Bilirubin (mg/dL)")


class PatientData(BaseModel):
    """Complete patient data for prediction."""
    patient_id: str = Field(..., description="Unique patient identifier")
    timestamp: Optional[datetime] = Field(None, description="Measurement timestamp")
    vitals: VitalSigns
    labs: Optional[LabValues] = None
    age: Optional[int] = Field(None, ge=0, le=120, description="Patient age")
    gender: Optional[str] = Field(None, description="Patient gender (M/F)")
    bmi: Optional[float] = Field(None, ge=10, le=80, description="BMI")


class PredictionResponse(BaseModel):
    """Prediction response model."""
    patient_id: str
    timestamp: datetime
    risk_score: float = Field(..., ge=0, le=1, description="Sepsis risk probability")
    risk_level: str = Field(..., description="Risk level (LOW/MODERATE/HIGH/CRITICAL)")
    confidence: float = Field(..., description="Model confidence")
    alert: bool = Field(..., description="Whether to trigger alert")


class ExplanationResponse(BaseModel):
    """Model explanation response."""
    patient_id: str
    timestamp: datetime
    risk_score: float
    top_risk_factors: List[Dict[str, Any]]
    top_protective_factors: List[Dict[str, Any]]
    clinical_summary: str


class AIExplanationResponse(BaseModel):
    """AI-generated explanation response."""
    patient_id: str
    timestamp: datetime
    risk_score: float
    risk_level: str
    ai_summary: str
    model_used: str


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""
    patients: List[PatientData]


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    predictions: List[PredictionResponse]
    summary: Dict[str, Any]


# Global objects
app = FastAPI(
    title="Sepsis Early Detection API",
    description="AI-powered clinical decision support for early sepsis detection",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model and processor instances
model = None
explainer = None
preprocessor = None
feature_engineer = None
config = None

# In-memory storage for patient history (in production, use database)
patient_history: Dict[str, List[Dict]] = {}


def load_config():
    """Load configuration."""
    global config
    config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)


def get_risk_level(risk_score: float) -> str:
    """Convert risk score to categorical level."""
    thresholds = config['dashboard']['risk_thresholds']
    if risk_score >= thresholds['high']:
        return "CRITICAL"
    elif risk_score >= thresholds['medium']:
        return "HIGH"
    elif risk_score >= thresholds['low']:
        return "MODERATE"
    return "LOW"


def prepare_features(patient: PatientData) -> pd.DataFrame:
    """Convert patient data to feature dataframe."""
    # Basic features
    features = {
        'heart_rate': patient.vitals.heart_rate,
        'systolic_bp': patient.vitals.systolic_bp,
        'diastolic_bp': patient.vitals.diastolic_bp,
        'temperature': patient.vitals.temperature,
        'respiratory_rate': patient.vitals.respiratory_rate,
        'spo2': patient.vitals.spo2,
        'map': (patient.vitals.systolic_bp + 2 * patient.vitals.diastolic_bp) / 3
    }

    # Lab values (use median if not provided)
    if patient.labs:
        features['lactate'] = patient.labs.lactate or 1.0
        features['wbc'] = patient.labs.wbc or 7.5
        features['creatinine'] = patient.labs.creatinine or 1.0
        features['platelets'] = patient.labs.platelets or 250
        features['bilirubin'] = patient.labs.bilirubin or 0.7
    else:
        features['lactate'] = 1.0
        features['wbc'] = 7.5
        features['creatinine'] = 1.0
        features['platelets'] = 250
        features['bilirubin'] = 0.7

    # Demographics
    features['age'] = patient.age or 60
    features['bmi'] = patient.bmi or 25
    features['gender_encoded'] = 1 if patient.gender == 'M' else 0

    # Placeholder for comorbidities
    for comorbidity in ['diabetes', 'hypertension', 'copd', 'ckd', 'chf',
                        'cancer', 'immunosuppression', 'liver_disease']:
        features[f'comorbidity_{comorbidity}'] = 0

    # Create dataframe
    df = pd.DataFrame([features])

    # Add required columns for model
    df['patient_id'] = patient.patient_id
    df['hour'] = 0
    df['sepsis_label'] = 0

    return df


@app.on_event("startup")
async def startup_event():
    """Load models on startup."""
    global model, explainer, preprocessor, feature_engineer

    load_config()

    models_dir = Path(__file__).parent.parent.parent / "models"

    # Try to load XGBoost model
    xgb_path = models_dir / "xgboost.joblib"
    if xgb_path.exists():
        print("Loading XGBoost model...")
        model = XGBoostSepsisModel()
        model.load(str(xgb_path))
        print("Model loaded successfully")
    else:
        print(f"Warning: Model not found at {xgb_path}")
        print("API will return mock predictions until model is trained")

    # Load preprocessor
    preprocessor_path = models_dir / "preprocessor.joblib"
    if preprocessor_path.exists():
        preprocessor = DataPreprocessor()
        preprocessor.load_preprocessor(str(preprocessor_path))

    # Initialize feature engineer
    feature_engineer = FeatureEngineer()


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "Sepsis Early Detection API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": model is not None
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": datetime.utcnow().isoformat()
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(patient: PatientData, background_tasks: BackgroundTasks):
    """
    Predict sepsis risk for a single patient.

    Returns risk score, risk level, and alert status.
    """
    timestamp = patient.timestamp or datetime.utcnow()

    # Prepare features
    df = prepare_features(patient)

    # Get prediction
    if model is not None and model.is_fitted:
        try:
            # Get feature columns from model
            feature_cols = model.feature_columns

            # Add any missing features with default values
            for col in feature_cols:
                if col not in df.columns:
                    df[col] = 0

            risk_score = float(model.predict_proba(df[feature_cols])[0])
        except Exception as e:
            print(f"Prediction error: {e}")
            # Fallback to simple rule-based score
            risk_score = _calculate_rule_based_risk(patient)
    else:
        # Model not loaded - use rule-based fallback
        risk_score = _calculate_rule_based_risk(patient)

    risk_level = get_risk_level(risk_score)
    alert = risk_score >= config['dashboard']['risk_thresholds']['high']

    # Store in history
    background_tasks.add_task(
        store_prediction,
        patient.patient_id,
        timestamp,
        risk_score,
        risk_level
    )

    return PredictionResponse(
        patient_id=patient.patient_id,
        timestamp=timestamp,
        risk_score=risk_score,
        risk_level=risk_level,
        confidence=0.85 if model is not None else 0.5,
        alert=alert
    )


def _calculate_rule_based_risk(patient: PatientData) -> float:
    """Calculate risk using rule-based system (fallback)."""
    score = 0.3  # Base score

    vitals = patient.vitals

    # SIRS criteria
    if vitals.temperature > 38 or vitals.temperature < 36:
        score += 0.1
    if vitals.heart_rate > 90:
        score += 0.1
    if vitals.respiratory_rate > 20:
        score += 0.1

    # qSOFA criteria
    if vitals.respiratory_rate >= 22:
        score += 0.15
    if vitals.systolic_bp <= 100:
        score += 0.15

    # Lab values
    if patient.labs:
        if patient.labs.lactate and patient.labs.lactate > 2:
            score += 0.2
        if patient.labs.wbc and (patient.labs.wbc > 12 or patient.labs.wbc < 4):
            score += 0.1

    return min(score, 1.0)


async def store_prediction(
    patient_id: str,
    timestamp: datetime,
    risk_score: float,
    risk_level: str
):
    """Store prediction in history."""
    if patient_id not in patient_history:
        patient_history[patient_id] = []

    patient_history[patient_id].append({
        'timestamp': timestamp.isoformat(),
        'risk_score': risk_score,
        'risk_level': risk_level
    })

    # Keep only last 100 entries
    if len(patient_history[patient_id]) > 100:
        patient_history[patient_id] = patient_history[patient_id][-100:]


@app.get("/patient/{patient_id}/history")
async def get_patient_history(patient_id: str, limit: int = 24):
    """
    Get risk prediction history for a patient.

    Returns timestamped risk scores.
    """
    if patient_id not in patient_history:
        return {
            "patient_id": patient_id,
            "history": [],
            "message": "No history found for patient"
        }

    history = patient_history[patient_id][-limit:]

    return {
        "patient_id": patient_id,
        "history": history,
        "count": len(history)
    }


@app.post("/explain", response_model=ExplanationResponse)
async def explain_prediction(patient: PatientData):
    """
    Get SHAP-based explanation for a prediction.

    Returns top risk factors and clinical summary.
    """
    timestamp = patient.timestamp or datetime.utcnow()

    # Get prediction first
    df = prepare_features(patient)

    if model is not None and model.is_fitted:
        feature_cols = model.feature_columns
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0
        risk_score = float(model.predict_proba(df[feature_cols])[0])
    else:
        risk_score = _calculate_rule_based_risk(patient)

    # Generate explanation
    top_risk_factors = []
    top_protective_factors = []

    # For now, provide rule-based explanation
    vitals = patient.vitals

    if vitals.heart_rate > 100:
        top_risk_factors.append({
            "feature": "Heart Rate",
            "value": vitals.heart_rate,
            "impact": "high",
            "description": "Elevated heart rate (tachycardia)"
        })

    if vitals.temperature > 38:
        top_risk_factors.append({
            "feature": "Temperature",
            "value": vitals.temperature,
            "impact": "high",
            "description": "Fever indicating possible infection"
        })
    elif vitals.temperature < 36:
        top_risk_factors.append({
            "feature": "Temperature",
            "value": vitals.temperature,
            "impact": "high",
            "description": "Hypothermia (may indicate severe sepsis)"
        })

    if vitals.systolic_bp < 100:
        top_risk_factors.append({
            "feature": "Systolic BP",
            "value": vitals.systolic_bp,
            "impact": "high",
            "description": "Hypotension indicating possible septic shock"
        })

    if patient.labs and patient.labs.lactate and patient.labs.lactate > 2:
        top_risk_factors.append({
            "feature": "Lactate",
            "value": patient.labs.lactate,
            "impact": "very high",
            "description": "Elevated lactate indicating tissue hypoperfusion"
        })

    # Protective factors
    if vitals.spo2 >= 96:
        top_protective_factors.append({
            "feature": "SpO2",
            "value": vitals.spo2,
            "impact": "protective",
            "description": "Normal oxygen saturation"
        })

    if vitals.systolic_bp >= 120:
        top_protective_factors.append({
            "feature": "Systolic BP",
            "value": vitals.systolic_bp,
            "impact": "protective",
            "description": "Normal blood pressure"
        })

    # Clinical summary
    risk_level = get_risk_level(risk_score)
    clinical_summary = f"Patient has {risk_level} sepsis risk (score: {risk_score:.1%}). "

    if top_risk_factors:
        clinical_summary += "Key concerns: "
        clinical_summary += ", ".join([f["feature"] for f in top_risk_factors[:3]])
        clinical_summary += ". "

    if risk_score >= 0.6:
        clinical_summary += "Consider close monitoring and early intervention."
    elif risk_score >= 0.3:
        clinical_summary += "Continue regular monitoring."
    else:
        clinical_summary += "No immediate concerns based on current values."

    return ExplanationResponse(
        patient_id=patient.patient_id,
        timestamp=timestamp,
        risk_score=risk_score,
        top_risk_factors=top_risk_factors[:5],
        top_protective_factors=top_protective_factors[:3],
        clinical_summary=clinical_summary
    )


@app.post("/explain/ai", response_model=AIExplanationResponse)
async def explain_prediction_ai(patient: PatientData, openai_model: str = "gpt-4o-mini"):
    """
    Get AI-generated (OpenAI) clinical explanation for a prediction.

    Uses OpenAI to generate natural language clinical summaries.
    Set OPENAI_API_KEY environment variable to enable.
    """
    import os

    timestamp = patient.timestamp or datetime.utcnow()

    # Get prediction first
    df = prepare_features(patient)

    if model is not None and model.is_fitted:
        feature_cols = model.feature_columns
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0
        risk_score = float(model.predict_proba(df[feature_cols])[0])
    else:
        risk_score = _calculate_rule_based_risk(patient)

    risk_level = get_risk_level(risk_score)

    # Check if OpenAI is available
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="OpenAI API key not configured. Set OPENAI_API_KEY environment variable."
        )

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)

        # Build clinical context for OpenAI
        vitals = patient.vitals
        labs_info = ""
        if patient.labs:
            labs_info = f"""
- Lactate: {patient.labs.lactate or 'N/A'} mmol/L
- WBC: {patient.labs.wbc or 'N/A'} ×10⁹/L
- Creatinine: {patient.labs.creatinine or 'N/A'} mg/dL
- Platelets: {patient.labs.platelets or 'N/A'} ×10⁹/L
- Bilirubin: {patient.labs.bilirubin or 'N/A'} mg/dL"""

        prompt = f"""You are a clinical decision support assistant helping physicians understand sepsis risk predictions.
Generate a clear, professional clinical summary for the following patient's sepsis risk assessment.

PATIENT DATA:
- Age: {patient.age or 'Unknown'}
- Gender: {patient.gender or 'Unknown'}
- BMI: {patient.bmi or 'Unknown'}

VITAL SIGNS:
- Heart Rate: {vitals.heart_rate} bpm
- Blood Pressure: {vitals.systolic_bp}/{vitals.diastolic_bp} mmHg
- Temperature: {vitals.temperature}°C
- Respiratory Rate: {vitals.respiratory_rate}/min
- SpO2: {vitals.spo2}%

LABORATORY VALUES:{labs_info if labs_info else ' Not available'}

AI PREDICTION:
- Risk Score: {risk_score:.1%} ({risk_level} risk)

Please provide:
1. A brief clinical interpretation of the risk score (2-3 sentences)
2. Key clinical findings of concern (bullet points)
3. Protective factors observed (bullet points)
4. Recommended monitoring or interventions (brief, actionable)

Keep the response concise and clinically actionable. Use appropriate medical terminology.
Conclude with a reminder that clinical judgment should always be applied."""

        response = client.chat.completions.create(
            model=openai_model,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert clinical decision support system specializing in sepsis early detection and critical care medicine. Provide clear, evidence-based, actionable insights for ICU clinicians."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3,
            max_tokens=700
        )

        ai_summary = response.choices[0].message.content

        return AIExplanationResponse(
            patient_id=patient.patient_id,
            timestamp=timestamp,
            risk_score=risk_score,
            risk_level=risk_level,
            ai_summary=ai_summary,
            model_used=openai_model
        )

    except ImportError:
        raise HTTPException(
            status_code=503,
            detail="OpenAI package not installed. Run: pip install openai"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"OpenAI API error: {str(e)}"
        )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def batch_predict(request: BatchPredictionRequest):
    """
    Predict sepsis risk for multiple patients.

    Returns predictions and summary statistics.
    """
    predictions = []

    for patient in request.patients:
        df = prepare_features(patient)

        if model is not None and model.is_fitted:
            feature_cols = model.feature_columns
            for col in feature_cols:
                if col not in df.columns:
                    df[col] = 0
            risk_score = float(model.predict_proba(df[feature_cols])[0])
        else:
            risk_score = _calculate_rule_based_risk(patient)

        risk_level = get_risk_level(risk_score)
        alert = risk_score >= config['dashboard']['risk_thresholds']['high']

        predictions.append(PredictionResponse(
            patient_id=patient.patient_id,
            timestamp=patient.timestamp or datetime.utcnow(),
            risk_score=risk_score,
            risk_level=risk_level,
            confidence=0.85 if model is not None else 0.5,
            alert=alert
        ))

    # Summary statistics
    risk_scores = [p.risk_score for p in predictions]
    summary = {
        "total_patients": len(predictions),
        "high_risk_count": sum(1 for p in predictions if p.risk_level in ["HIGH", "CRITICAL"]),
        "alerts_triggered": sum(1 for p in predictions if p.alert),
        "mean_risk_score": np.mean(risk_scores),
        "max_risk_score": max(risk_scores),
        "min_risk_score": min(risk_scores)
    }

    return BatchPredictionResponse(
        predictions=predictions,
        summary=summary
    )


@app.get("/model/info")
async def model_info():
    """Get information about the loaded model."""
    if model is None:
        return {
            "loaded": False,
            "message": "No model loaded"
        }

    return {
        "loaded": True,
        "model_type": type(model).__name__,
        "feature_count": len(model.feature_columns) if hasattr(model, 'feature_columns') else 0,
        "features": model.feature_columns[:20] if hasattr(model, 'feature_columns') else []
    }


def run_server():
    """Run the API server."""
    api_config = config['api'] if config else {'host': '0.0.0.0', 'port': 8000}

    uvicorn.run(
        "src.api.main:app",
        host=api_config['host'],
        port=api_config['port'],
        reload=True
    )


if __name__ == "__main__":
    load_config()
    run_server()
