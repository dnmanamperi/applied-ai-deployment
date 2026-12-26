"""Pydantic schema validation for Foundation Model electrical dispatch outputs."""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator

ALLOWED_SEVERITY_LEVELS = ["INFORMATIONAL", "LOW", "MEDIUM", "HIGH", "CRITICAL_EMERGENCY"]
ALLOWED_PPE_LEVELS = ["STANDARD_ARC_FLASH_CAT1", "ARC_FLASH_CAT2", "ARC_FLASH_CAT4_HOOD", "FULL_DE_ENERGIZED_GROUNDED"]

class SwitchingStep(BaseModel):
    step_number: int = Field(..., ge=1, description="Sequential order of switching operation")
    component: str = Field(..., description="Electrical component e.g. CB-401, Disconnector-B, Earth Switch")
    action: str = Field(..., description="Action e.g. OPEN, CLOSE, RACK_OUT, APPLY_EARTH")
    safety_check: str = Field(..., description="Mandatory safety verification before proceeding")

class HandoverDispatchPlan(BaseModel):
    fault_classification: str = Field(..., description="Confirmed ML fault classification")
    severity: str = Field(..., description="Incident severity level")
    ppe_required: str = Field(..., description="Mandatory IEEE/NFPA 70E PPE category")
    root_cause_analysis: str = Field(..., min_length=20, description="Technical engineering summary")
    isolation_required: bool = Field(..., description="Whether immediate transformer de-energization is needed")
    switching_procedure: List[SwitchingStep] = Field(..., min_items=1, description="Ordered electrical switching steps")
    regulatory_handover_notes: str = Field(..., min_length=15, description="Shift supervisor handover note")
    
    @field_validator("severity")
    def validate_severity(cls, v):
        if v.upper() not in ALLOWED_SEVERITY_LEVELS:
            raise ValueError(f"Invalid severity {v}. Must be one of {ALLOWED_SEVERITY_LEVELS}")
        return v.upper()

    @field_validator("ppe_required")
    def validate_ppe(cls, v):
        if v.upper() not in ALLOWED_PPE_LEVELS:
            raise ValueError(f"Invalid PPE level {v}. Must be one of {ALLOWED_PPE_LEVELS}")
        return v.upper()
