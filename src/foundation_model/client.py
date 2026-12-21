"""Managed Foundation Model Client with End-to-End Safety Pipeline.

Steps:
1. Protect sensitive information (PII / credentials sanitization).
2. Invoke managed FM (Google Gemini API / Mock cloud adapter).
3. Validate output against strict Pydantic schema.
4. Pass output through electrical safety guardrails.
5. In case of API failure / timeout / guardrail failure, safely fall back to deterministic IEEE template.
"""

import json
import os
import requests
from typing import Any, Dict, Optional, Tuple

from src.foundation_model.pii_sanitizer import sanitize_sensitive_input
from src.foundation_model.schema import HandoverDispatchPlan, SwitchingStep
from src.foundation_model.guardrails import verify_output_safety_guardrails
from src.foundation_model.fallback import get_deterministic_fallback

class FoundationModelDispatchEngine:
    def __init__(self, api_key: Optional[str] = None, timeout: int = 8):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.timeout = timeout
        # Using Gemini 1.5 Flash endpoint (or Gemini 2.5/Gemini standard endpoint)
        self.api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={self.api_key}"

    def build_prompt(self, sanitized_notes: str, fault_classification: str, telemetry: Dict[str, Any]) -> str:
        return f"""You are an expert electrical transmission operations engineer.
A high-voltage power transformer fault has been detected by a deployed ML model.
ML Fault Classification: {fault_classification}
Substation Telemetry: {json.dumps(telemetry)}
Operator Dispatch Notes: {sanitized_notes}

Respond ONLY with a valid JSON object matching this exact schema:
{{
  "fault_classification": "{fault_classification}",
  "severity": "CRITICAL_EMERGENCY" or "HIGH" or "MEDIUM" or "LOW" or "INFORMATIONAL",
  "ppe_required": "ARC_FLASH_CAT4_HOOD" or "ARC_FLASH_CAT2" or "STANDARD_ARC_FLASH_CAT1" or "FULL_DE_ENERGIZED_GROUNDED",
  "root_cause_analysis": "Detailed technical analysis explaining the physical failure mechanism (at least 20 chars)",
  "isolation_required": true or false,
  "switching_procedure": [
    {{
      "step_number": 1,
      "component": "HV_CIRCUIT_BREAKER_CB1",
      "action": "OPEN",
      "safety_check": "Verify current 0 A"
    }}
  ],
  "regulatory_handover_notes": "Supervisor handover notes (at least 15 chars)"
}}
Do NOT include markdown formatting, backticks, or any additional text. Return strictly the raw JSON object."""

    def invoke_remote_fm(self, prompt: str) -> str:
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            raise ConnectionError("No live FM API key configured. Exercising safe dependency handling.")

        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [{
                "parts": [{"text": prompt}]
            }],
            "generationConfig": {
                "temperature": 0.1,
                "response_mime_type": "application/json"
            }
        }
        resp = requests.post(self.api_url, headers=headers, json=payload, timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"FM API error {resp.status_code}: {resp.text}")

        res_json = resp.json()
        raw_text = res_json["candidates"][0]["content"]["parts"][0]["text"]
        return raw_text

    def generate_dispatch_plan(
        self,
        operator_notes: str,
        fault_classification: str,
        telemetry: Dict[str, Any],
        simulate_failure: bool = False
    ) -> Dict[str, Any]:
        """
        Executes the full guarded foundation model workflow.
        """
        # Step 1: Sensitive Data Protection / PII Handling
        sanitized_notes, redactions = sanitize_sensitive_input(operator_notes)
        prompt = self.build_prompt(sanitized_notes, fault_classification, telemetry)

        # Step 2: Safe Invocation with Dependency Failure Handling
        raw_response = None
        source = "MANAGED_FOUNDATION_MODEL"
        failure_reason = None

        if simulate_failure:
            failure_reason = "Simulated upstream FM network timeout / API quota error."
        else:
            try:
                raw_response = self.invoke_remote_fm(prompt)
            except Exception as e:
                failure_reason = f"FM Dependency Failure: {str(e)}"

        # Step 3: Schema Validation
        plan_obj = None
        if raw_response and not failure_reason:
            try:
                # Strip markdown code blocks if present
                clean_json_str = raw_response.strip()
                if clean_json_str.startswith("```json"):
                    clean_json_str = clean_json_str[7:]
                if clean_json_str.endswith("```"):
                    clean_json_str = clean_json_str[:-3]
                clean_json_str = clean_json_str.strip()

                parsed = json.loads(clean_json_str)
                plan_obj = HandoverDispatchPlan(**parsed)
            except Exception as e:
                failure_reason = f"Schema validation failed: {str(e)}"

        # Step 4: Guardrail Verification
        if plan_obj and not failure_reason:
            is_safe, violations = verify_output_safety_guardrails(plan_obj)
            if not is_safe:
                failure_reason = f"Guardrail intervention: {', '.join(violations)}"
                plan_obj = None

        # Step 5: Safe Deterministic Fallback if Failure Occurred
        if failure_reason or plan_obj is None:
            source = "SAFE_DETERMINISTIC_FALLBACK"
            plan_obj = get_deterministic_fallback(fault_classification)

        return {
            "dispatch_plan": plan_obj.model_dump(),
            "execution_source": source,
            "failure_reason": failure_reason,
            "pii_redactions": redactions,
            "input_sanitized": sanitized_notes
        }
