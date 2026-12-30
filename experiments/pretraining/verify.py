import hashlib
import json
import sys
from pathlib import Path

import torch


def verify(step, path):
    refs = json.load(open("manifest.json"))["refs"][str(step)]["tensors"]
    weights = torch.load(Path(path) / "model.pt", map_location="cpu", weights_only=True)
    got = {}
    for k, v in weights.items():
        a = v.detach().cpu().contiguous().numpy()
        got[k.removeprefix("module.")] = [
            str(a.dtype),
            list(a.shape),
            hashlib.sha256(a).hexdigest(),
        ]
    bad = sorted(k for k in refs.keys() | got.keys() if refs.get(k) != got.get(k))
    result = dict(
        step=step,
        matched=sum(got.get(k) == v for k, v in refs.items()),
        expected=len(refs),
        different=bad,
        tensors=got,
    )
    Path("checks").mkdir(exist_ok=True)
    tmp = Path(f"checks/{step}.tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(f"checks/{step}.json")
    print("PARITY", step, result["matched"], len(refs), bad[:1], flush=True)

    if bad:
        Path("mismatch").write_text(str(step))
        raise RuntimeError(
            f"Checkpoint mismatch at {step}: {len(bad)} tensors, first {bad[0]}"
        )


if __name__ == "__main__":
    verify(int(sys.argv[1]), sys.argv[2])
