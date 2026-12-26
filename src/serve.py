"""Production FastAPI serving application for Substation Transformer Fault Diagnostic.

Integrates with modular InferenceEngine and YAML configuration.
"""

import os
from typing import Dict, List, Optional
from fastapi import Depends, FastAPI, Header, HTTPException, Security, status
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from src.configs import load_config
from src.inference_engine import InferenceEngine

config = load_config("configs/config.yaml")
EXPECTED_API_KEY = os.environ.get("API_AUTH_TOKEN", config.get("inference_engine", {}).get("auth_token", "substation-secret-key-2026"))

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

app = FastAPI(
    title="Smart Grid Transformer Forecasting & Anomaly API",
    version=config.get("project", {}).get("version", "2.0.0"),
    description="""
### Real-Time High-Voltage Electrical Transformer Diagnostics
Integrated Deep Learning forecaster and Autoencoder anomaly detection system on the **ETTh1** benchmark.

- **Interactive Portal**: Access the live graphical telemetry portal at [`/dashboard`](/dashboard).
- **Authentication**: Requires `X-API-Key` header with token `substation-secret-key-2026`.
- **Architectures**: Supports real-time switching between **Transformer** (Multi-Head Self-Attention) and **LSTM**.
- **Governance**: Governed via immutable model registry lifecycle & IEEE C57 automated dispatch safety guardrails.
    """,
    docs_url=None,
    redoc_url="/redoc"
)

class TimeStepRecord(BaseModel):
    date: str = Field(..., example="2018-06-26 19:00:00")
    HUFL: float
    HULL: float
    MUFL: float
    MULL: float
    LUFL: float
    LULL: float
    OT: float

class WindowPayload(BaseModel):
    substation_id: str = Field(..., example="SUB-HV-401")
    transformer_id: str = Field(..., example="TR-TX-02")
    forecaster: Optional[str] = Field("transformer", description="Active forecaster architecture ('transformer' or 'lstm')", example="transformer")
    window: List[TimeStepRecord]

class PredictionResponse(BaseModel):
    substation_id: str
    transformer_id: str
    model_version: str
    forecaster: str
    forecast_ot_c: List[float]
    max_forecast_ot_c: float
    autoencoder_mse: float
    is_anomaly: bool
    status: str

# Lazy initialized engine
_ENGINE = None

def get_engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = InferenceEngine("configs/config.yaml")
    return _ENGINE

def verify_authentication(
    x_api_key: Optional[str] = Security(api_key_header),
    authorization: Optional[str] = Header(None, include_in_schema=False)
):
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

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
@app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
def dashboard():
    template_path = os.path.join(os.path.dirname(__file__), "templates", "dashboard.html")
    if os.path.exists(template_path):
        with open(template_path, "r", encoding="utf-8") as f:
            return f.read()
    return RedirectResponse(url="/docs")


@app.get("/docs", include_in_schema=False)
def custom_swagger_ui():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title="Smart Grid Diagnostic API — Swagger Documentation",
        swagger_favicon_url="https://fastapi.tiangolo.com/img/favicon.png",
        swagger_ui_parameters={
            "defaultModelsExpandDepth": 1,
            "docExpansion": "list",
            "filter": True,
            "syntaxHighlight.theme": "monokai"
        }
    )


@app.get("/health")
def health_check():
    try:
        engine = get_engine()
        return {
            "status": "HEALTHY",
            "active_model_version": engine.version,
            "forecaster": engine.forecaster_type,
            "service": "smart-grid-dl-forecasting"
        }
    except Exception as e:
        return {
            "status": "DEGRADED",
            "error": str(e)
        }

@app.post("/predict", response_model=PredictionResponse)
def predict_window(payload: WindowPayload, token: str = Security(verify_authentication)):
    engine = get_engine()
    window_records = [r.model_dump() for r in payload.window]
    res = engine.predict_window(window_records, forecaster_override=payload.forecaster)

    return PredictionResponse(
        substation_id=payload.substation_id,
        transformer_id=payload.transformer_id,
        model_version=res["model_version"],
        forecaster=res["forecaster"],
        forecast_ot_c=res["forecast_ot_c"],
        max_forecast_ot_c=res["max_forecast_ot_c"],
        autoencoder_mse=res["autoencoder_mse"],
        is_anomaly=res["is_anomaly"],
        status=res["status"],
    )
