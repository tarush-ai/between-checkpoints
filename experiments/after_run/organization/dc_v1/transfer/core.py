"""Shared descriptor checks. No device or operator state at import."""
from hashlib import sha256
import json
import re


class Invalid(ValueError):
    """Malformed, disallowed, contaminated or internally inconsistent input."""


class Unsupported(Exception):
    """An indispensable scientific operand is absent."""


class MissingProvider(Unsupported):
    pass


def require(condition, message):
    if not condition:
        raise Invalid(message)


def need(condition, message):
    if not condition:
        raise Unsupported(message)


def named(value):
    return (isinstance(value, str) and value.strip() == value
            and value not in ("", "*", "REQUIRED", "TBD"))


def pin(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def digest(obj):
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode("utf-8")
    return sha256(raw).hexdigest()


def gpu(device, *arrays):
    import torch
    dev = torch.device(device)
    require(dev.type == "cuda" and dev.index is not None and torch.cuda.is_available()
            and torch.cuda.current_device() == dev.index, "assigned CUDA device")
    for x in arrays:
        require(isinstance(x, torch.Tensor) and x.device == dev
                and bool(torch.isfinite(x).all()), "finite scoped CUDA tensor")
    return torch


def service(services, name):
    fn = services.get(name)
    if not callable(fn):
        raise MissingProvider(name)
    return fn
