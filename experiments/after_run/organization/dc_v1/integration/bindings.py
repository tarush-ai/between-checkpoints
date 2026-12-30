"""Canonical digest used by the study snapshots and forecasts."""
from hashlib import sha256
import json


def digest(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                             allow_nan=False, separators=(",", ":")).encode()).hexdigest()
