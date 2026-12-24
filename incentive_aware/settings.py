"""Shared settings for the three reward search methods."""

import hashlib

MODEL = "gpt-6.1-sol"
DEFAULT_REASONING = "high"
MODEL_FINGERPRINT = hashlib.sha256(MODEL.encode()).hexdigest()


def check_reasoning(value):
    if value != DEFAULT_REASONING:
        raise ValueError("Reasoning must be " + repr(DEFAULT_REASONING))
    return value
