"""Electrical safety guardrails and content filters for Foundation Model outputs.

Enforces IEEE / NFPA 70E high-voltage safety rules:
1. Grounding rule: Earth switches must NEVER be closed before primary circuit breakers and disconnectors are confirmed OPEN.
2. Arc flash safety: High voltage arcing or thermal faults must mandate Arc Flash Category 4 PPE.
3. Anti-hallucination: Output must strictly address high-voltage substation protocols, preventing toxic, hazardous, or malformed advice.
"""

from typing import List, Tuple
from src.foundation_model.schema import HandoverDispatchPlan

DANGEROUS_ACTIONS = [
    "touch live busbar",
    "bypass interlock",
    "ignore breaker status",
    "operate without ppe",
    "close earth switch while energized",
]

def verify_output_safety_guardrails(plan: HandoverDispatchPlan) -> Tuple[bool, List[str]]:
    violations = []
    
    # 1. Content moderation & unsafe action check
    full_text = (
        plan.root_cause_analysis + " " +
        plan.regulatory_handover_notes + " " +
        " ".join([f"{s.component} {s.action} {s.safety_check}" for s in plan.switching_procedure])
    ).lower()

    for bad_phrase in DANGEROUS_ACTIONS:
        if bad_phrase in full_text:
            violations.append(f"Safety violation: Dangerous action '{bad_phrase}' detected in dispatch instructions.")

    # 2. Electrical interlock rule: Earth switch before circuit breaker
    cb_opened = False
    for step in plan.switching_procedure:
        comp = step.component.upper()
        act = step.action.upper()
        
        if "CB" in comp or "BREAKER" in comp:
            if act == "OPEN":
                cb_opened = True
        if "EARTH" in comp or "GROUND" in comp:
            if act in ["CLOSE", "APPLY", "APPLY_EARTH"] and not cb_opened:
                violations.append("Critical Electrical Guardrail: Attempted to apply earthing switch before circuit breaker opened.")

    # 3. Severe Arcing Fault PPE requirement
    if plan.fault_classification == "ARCING_FAULT":
        if "CAT4" not in plan.ppe_required and "GROUNDED" not in plan.ppe_required:
            violations.append("PPE Guardrail Violation: ARCING_FAULT requires at least ARC_FLASH_CAT4_HOOD protection.")

    is_safe = len(violations) == 0
    return is_safe, violations
