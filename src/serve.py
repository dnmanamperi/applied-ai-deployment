"""Production FastAPI serving application for Substation Transformer Fault Diagnostic.

Integrates with modular InferenceEngine and YAML configuration.
"""

import os
from typing import Dict, Optional
from fastapi import FastAPI, Header, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from src.configs import load_config
from src.inference_engine import InferenceEngine

config = load_config("configs/config.yaml")
EXPECTED_API_KEY = os.environ.get("API_AUTH_TOKEN", config.get("inference_engine", {}).get("auth_token", "substation-secret-key-2026"))

app = FastAPI(
    title="Grid Transformer Fault Diagnostic API",
    version=config.get("project", {}).get("version", "1.0.0"),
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

# Lazy initialized engine
_ENGINE = None

def get_engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = InferenceEngine("configs/config.yaml")
    return _ENGINE

def verify_authentication(x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
                          authorization: Optional[str] = Header(None)):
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
        engine = get_engine()
        return {
            "status": "HEALTHY",
            "active_model_version": engine._active_version,
            "service": "grid-transformer-fault-diagnostic"
        }
    except Exception as e:
        return {
            "status": "DEGRADED",
            "error": str(e)
        }

@app.post("/predict", response_model=PredictionResponse)
def predict_fault(payload: TelemetryPayload, token: str = Security(verify_authentication)):
    engine = get_engine()
    telemetry_data = payload.model_dump()
    sub_id = telemetry_data.pop("substation_id")
    tx_id = telemetry_data.pop("transformer_id")

    predicted_fault, confidence, prob_dict, active_version = engine.predict(telemetry_data)

    return PredictionResponse(
        substation_id=sub_id,
        transformer_id=tx_id,
        predicted_fault=predicted_fault,
        confidence=confidence,
        probabilities=prob_dict,
        model_version=active_version,
        status="SUCCESS"
    )

@app.post("/admin/reload")
def reload_model(token: str = Security(verify_authentication)):
    engine = get_engine()
    v = engine.reload()
    return {"message": "Model reloaded successfully", "active_version": v}
