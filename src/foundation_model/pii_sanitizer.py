"""Sensitive data protection and PII sanitization for electrical grid dispatch logs.

Redacts:
- Substation personnel names
- Phone numbers
- Email addresses
- Grid access passcodes, passwords, and API tokens
- Specific GPS coordinates / critical asset security identifiers
"""

import re
from typing import Dict, Tuple

# Regex patterns for infrastructure PII & sensitive credentials
PATTERNS = {
    "PHONE": r"(\+?\d{1,3}[-.\s]?)?\(?\d{2,4}\)?[-.\s]?\d{2,4}[-.\s]?\d{4}",
    "EMAIL": r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
    "CREDENTIAL": r"(?i)(password|secret|token|passcode|auth_key)\s*[:=]\s*['\"]?([A-Za-z0-9@#$%^&*!_-]+)['\"]?",
    "GRID_OPERATOR_NAME": r"(?i)(technician|operator|engineer|supervisor|reported by)\s*[:=]?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
    "GPS_COORDS": r"[-+]?\d{1,2}\.\d{4,8}\s*,\s*[-+]?\d{1,3}\.\d{4,8}",
}

def sanitize_sensitive_input(text: str) -> Tuple[str, Dict[str, int]]:
    """
    Sanitize sensitive information before sending prompt to Foundation Model.
    Returns sanitized text and dictionary of redacted item counts.
    """
    sanitized = text
    redaction_counts = {}

    # Redact credentials
    def redact_cred(match):
        return f"{match.group(1)}: [REDACTED_CREDENTIAL]"
    sanitized, c = re.subn(PATTERNS["CREDENTIAL"], redact_cred, sanitized)
    if c > 0:
        redaction_counts["credentials"] = c

    # Redact emails
    sanitized, c = re.subn(PATTERNS["EMAIL"], "[REDACTED_EMAIL]", sanitized)
    if c > 0:
        redaction_counts["emails"] = c

    # Redact phones
    sanitized, c = re.subn(PATTERNS["PHONE"], "[REDACTED_PHONE]", sanitized)
    if c > 0:
        redaction_counts["phones"] = c

    # Redact personnel names
    def redact_person(match):
        return f"{match.group(1)} [REDACTED_NAME]"
    sanitized, c = re.subn(PATTERNS["GRID_OPERATOR_NAME"], redact_person, sanitized)
    if c > 0:
        redaction_counts["personnel_names"] = c

    # Redact GPS coordinates
    sanitized, c = re.subn(PATTERNS["GPS_COORDS"], "[REDACTED_COORDINATES]", sanitized)
    if c > 0:
        redaction_counts["coordinates"] = c

    return sanitized, redaction_counts
