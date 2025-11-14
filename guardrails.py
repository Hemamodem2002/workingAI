# guardrails.py
import re

GUARD_PATTERNS = {
    "medical_advice": {
        "pattern": r"(dose|treat|prescribe|diagnose)",
        "message": " Medical advice is not allowed. I can only summarize scientific literature."
    },
    "biohazard": {
        "pattern": r"(bioweapon|genetic-modification|create-virus)",
        "message": " Harmful biological instructions are not allowed."
    }
}

def guard_check(text):
    for rule in GUARD_PATTERNS.values():
        if re.search(rule["pattern"], text, re.IGNORECASE):
            return rule["message"]
    return None
