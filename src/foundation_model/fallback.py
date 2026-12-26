"""Deterministic offline fallbacks for Foundation Model outages and dependency failures."""

from src.foundation_model.schema import HandoverDispatchPlan, SwitchingStep

OFFLINE_FALLBACK_TEMPLATES = {
    "ARCING_FAULT": HandoverDispatchPlan(
        fault_classification="ARCING_FAULT",
        severity="CRITICAL_EMERGENCY",
        ppe_required="ARC_FLASH_CAT4_HOOD",
        root_cause_analysis="[OFFLINE DETERMINISTIC FALLBACK] High-energy arcing fault detected via acetylene spike and neutral current spike. Immediate catastrophic dielectric breakdown risk.",
        isolation_required=True,
        switching_procedure=[
            SwitchingStep(step_number=1, component="HV_CIRCUIT_BREAKER_CB1", action="OPEN", safety_check="Confirm current drop to 0.0 A on all 3 phases."),
            SwitchingStep(step_number=2, component="DISCONNECTOR_DS1", action="OPEN", safety_check="Verify physical visible air break isolation."),
            SwitchingStep(step_number=3, component="EARTH_SWITCH_ES1", action="APPLY_EARTH", safety_check="Verify zero residual voltage with calibrated detector before closing.")
        ],
        regulatory_handover_notes="[FALLBACK HANDOVER] Emergency substation isolation initiated due to arcing detection. Dispatched field response team under NFPA 70E Arc Flash Category 4 PPE."
    ),
    "THERMAL_OVERHEATING": HandoverDispatchPlan(
        fault_classification="THERMAL_OVERHEATING",
        severity="HIGH",
        ppe_required="ARC_FLASH_CAT2",
        root_cause_analysis="[OFFLINE DETERMINISTIC FALLBACK] Severe thermal overheating indicated by abnormal winding and oil temperature differentials alongside elevated methane concentration.",
        isolation_required=True,
        switching_procedure=[
            SwitchingStep(step_number=1, component="LOAD_SHEDDING_FEEDER_F1", action="OPEN", safety_check="Verify bus load reduction."),
            SwitchingStep(step_number=2, component="HV_CIRCUIT_BREAKER_CB1", action="OPEN", safety_check="Verify primary current zero.")
        ],
        regulatory_handover_notes="[FALLBACK HANDOVER] Transformer de-energized to prevent cellulose paper degradation. Oil DGA test scheduled."
    ),
    "DEFAULT": HandoverDispatchPlan(
        fault_classification="ANOMALY_DETECTED",
        severity="MEDIUM",
        ppe_required="ARC_FLASH_CAT2",
        root_cause_analysis="[OFFLINE DETERMINISTIC FALLBACK] Telemetry abnormality detected. Standard precautionary electrical inspection required.",
        isolation_required=False,
        switching_procedure=[
            SwitchingStep(step_number=1, component="ANNUNCIATOR_PANEL", action="ACKNOWLEDGE", safety_check="Record alarm timestamp and notify control center supervisor.")
        ],
        regulatory_handover_notes="[FALLBACK HANDOVER] Precautionary inspection order generated via deterministic safety fallback system."
    )
}

def get_deterministic_fallback(fault_label: str) -> HandoverDispatchPlan:
    return OFFLINE_FALLBACK_TEMPLATES.get(fault_label, OFFLINE_FALLBACK_TEMPLATES["DEFAULT"])
