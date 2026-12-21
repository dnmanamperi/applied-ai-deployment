"""Production FastAPI serving application for Substation Transformer Fault Diagnostic.

Features:
- Authenticated inference via X-API-Key or Bearer token header.
- Dynamic model version loading from Model Registry.
- Strict input telemetry validation with Pydantic.
- Live model version reporting in responses.
- Health check and runtime rollback verification endpoint.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional
import joblib
from fastapi import FastAPI, Header, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, field_validator

from src.registry import ModelRegistry

API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

EXPECTED_API_KEY = os.environ.get("API_AUTH_TOKEN", "substation-secret-key-2026")

app = FastAPI(
    title="Grid Transformer Fault Diagnostic API",
    version="1.0.0",
    description="High-voltage substation transformer telemetry diagnosis with authenticated inference."
)

class TelemetryPayload(BaseModel):
    substation_id: str = Field(..., example="SUB-HV-401")
    transformer_id: str = Field(..., example="TR-TX-02")
    voltage_kv: float = Field(..., ge=0.0, le=500.0, example=126.5)
    current_load_amps: float = Field(..., ge=0.0, le=5000.0, example=520.0)
    thd_voltage_pct: float = Field(..., ge=0.0, le=100.0, example=5.8)
    neutral_current_amps: float = Field(..., ge=0.0, le=1000.0, example=24.5)
    winding_temp_c: float = Field(..., ge=-50.0, le=250.0, example=89.0)
    oil_temp_c: float = Field(..., ge=-50.0, le=200.0, example=76.0)
    h2_ppm: float = Field(..., ge=0.0, le=50000.0, example=340.0)
    ch4_ppm: float = Field(..., ge=0.0, le=50000.0, example=120.0)
    c2h2_ppm: float = Field(..., ge=0.0, le=50000.0, example=45.0)
    vibration_mms: float = Field(..., ge=0.0, le=100.0, example=4.8)

class PredictionResponse(BaseModel):
    substation_id: str
    transformer_id: str
    predicted_fault: str
    confidence: float
    probabilities: Dict[str, float]
    model_version: str
    status: str

# In-memory model container
_LOADED_MODEL_ARTIFACT = None
_LOADED_VERSION = None

def get_loaded_model():
    global _LOADED_MODEL_ARTIFACT, _LOADED_VERSION
    registry = ModelRegistry()
    active_version = registry.manifest.get("active_production_version")
    
    if not active_version:
        # Fallback to local default if registry empty
        active_version = os.environ.get("ACTIVE_MODEL_VERSION", "1.0.0")

    if _LOADED_VERSION != active_version or _LOADED_MODEL_ARTIFACT is None:
        model_path = os.path.join("artifacts", "models", f"transformer_fault_v{active_version}.joblib")
        if not os.path.exists(model_path):
            raise RuntimeError(f"Active model artifact file not found: {model_path}")
        _LOADED_MODEL_ARTIFACT = joblib.load(model_path)
        _LOADED_VERSION = active_version
        print(f"[API SERVER] Loaded model artifact version {_LOADED_VERSION}")

    return _LOADED_MODEL_ARTIFACT, _LOADED_VERSION

def verify_authentication(x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
                          authorization: Optional[str] = Header(None)):
    """Authenticate via X-API-Key or Bearer token"""
    token = None
    if x_api_key:
        token = x_api_key
    elif authorization and authorization.startswith("Bearer "):
        token = authorization.split(" ")[1]

    if not token or token != EXPECTED_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Invalid or missing API authentication credentials."
        )
    return token

@app.get("/health")
def health_check():
    try:
        _, active_version = get_loaded_model()
        return {
            "status": "HEALTHY",
            "active_model_version": active_version,
            "service": "grid-transformer-fault-diagnostic"
        }
    except Exception as e:
        return {
            "status": "DEGRADED",
            "error": str(e)
        }

@app.post("/predict", response_model=PredictionResponse)
def predict_fault(payload: TelemetryPayload, token: str = Security(verify_authentication)):
    artifact, version = get_loaded_model()
    pipeline = artifact["model"]
    features = artifact["features"]

    input_data = [[
        payload.voltage_kv,
        payload.current_load_amps,
        payload.thd_voltage_pct,
        payload.neutral_current_amps,
        payload.winding_temp_c,
        payload.oil_temp_c,
        payload.h2_ppm,
        payload.ch4_ppm,
        payload.c2h2_ppm,
        payload.vibration_mms,
    ]]

    preds = pipeline.predict(input_data)
    probs = pipeline.predict_proba(input_data)[0]
    classes = list(pipeline.classes_)

    prob_dict = {cls_name: round(float(probs[i]), 4) for i, cls_name in enumerate(classes)}
    predicted_label = str(preds[0])
    confidence = prob_dict[predicted_label]

    return PredictionResponse(
        substation_id=payload.substation_id,
        transformer_id=payload.transformer_id,
        predicted_fault=predicted_label,
        confidence=confidence,
        probabilities=prob_dict,
        model_version=version,
        status="SUCCESS"
    )

@app.post("/admin/reload")
def reload_model(token: str = Security(verify_authentication)):
    """Trigger model reload when registry promotes or rolls back a version"""
    global _LOADED_MODEL_ARTIFACT, _LOADED_VERSION
    _LOADED_MODEL_ARTIFACT = None
    _LOADED_VERSION = None
    artifact, version = get_loaded_model()
    return {"message": "Model reloaded successfully", "active_version": version}
