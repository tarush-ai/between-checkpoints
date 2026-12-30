"""Portable row commitments and native-state checks. Only load trusted native saves."""

import hashlib
import json
import struct
from pathlib import Path

D = Path(__file__).resolve().parent


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def typed(x):
    import numpy as np
    import torch

    if torch.is_tensor(x):
        t = x.detach().cpu().contiguous()
        return [
            "tensor",
            str(t.dtype),
            list(t.shape),
            hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy()).hexdigest(),
        ]
    if isinstance(x, np.ndarray):
        return [
            "array",
            x.dtype.str,
            list(x.shape),
            hashlib.sha256(x.tobytes()).hexdigest(),
        ]
    if isinstance(x, dict):
        return [
            "dict",
            sorted(
                [[typed(k), typed(v)] for k, v in x.items()],
                key=lambda pair: canonical(pair[0]),
            ),
        ]
    if isinstance(x, (list, tuple)):
        return [type(x).__name__, [typed(z) for z in x]]
    if isinstance(x, float):
        return ["float", struct.pack(">d", x).hex()]
    if x is None or isinstance(x, (int, str, bool)):
        return [type(x).__name__, x]
    raise TypeError(type(x))


def native(path):
    import torch

    result = {}
    for name in ("model.pt", "optim.pt", "train.pt"):
        # Native train.pt includes Python/NumPy RNG objects. Never accept untrusted pickles.
        x = torch.load(path / name, weights_only=name != "train.pt", map_location="cpu")
        if name == "train.pt":
            for k in ("checkpoints", "unsharded_checkpoints", "ephemeral_checkpoints"):
                x.pop(k, None)
        result[name] = hashlib.sha256(canonical(typed(x))).hexdigest()
        del x
    return result


class Verify:
    def __init__(self, offset=0):
        self.audit = json.loads((D / "audit.json").read_text())
        self.data = (D / "step-sha256.bin").read_bytes()
        if (
            hashlib.sha256(self.data).hexdigest()
            != self.audit["sha256"]["step-sha256.bin"]
        ):
            raise ValueError("Invalid reference table")
        self.at = offset

    def row(self, r):
        t = self.at + 1
        if (
            r["step"] != t
            or hashlib.sha256(canonical(r)).digest() != self.data[(t - 1) * 32 : t * 32]
        ):
            raise ValueError(f"Reference mismatch at expected update {t}")
        self.at = t

    def boundary(self, path, t):
        expected = json.loads((D / "native.json").read_text())[str(t)]
        got = native(path)
        if got != expected or self.at != t:
            raise ValueError((t, "native mismatch", got, expected, self.at))
        print("REFERENCE NATIVE OK", t, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("records", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=29052)
    a = p.parse_args()
    if not 0 <= a.start < a.end <= 29052:
        p.error("invalid interval")
    v = Verify(a.start)
    with a.records.open() as f:
        for line in f:
            v.row(json.loads(line))
    if v.at != a.end:
        raise ValueError(("wrong final step", v.at, a.end))
    print("Rows matched", a.start + 1, a.end)
