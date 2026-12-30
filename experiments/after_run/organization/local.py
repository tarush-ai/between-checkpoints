"""Run one original analysis stage against read-only local files."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

base = Path(__file__).resolve().parent
group, case, source = sys.argv[1:]
source = Path(source)
study = base / group
number = int(group[2:4])
sys.path[:0] = [str(study / "site"), str(study / "retrospective")]
spec = json.loads((source / "inputs.json").read_bytes())
if number < 20:
    item = dict(mode=case.rstrip("0123456789") if number == 14 else case,
                kind="native" if number == 10 else "stats")
else:
    cases = json.loads((study / "cases.json").read_bytes())
    if case not in cases:
        sys.exit(f"Unknown case {case}. See {study / 'cases.json'}")
    item = cases[case]
mode = item["mode"]
os.environ.update(DC_WAVE_STAGE=mode, DC_KEY=case if number < 20 else mode,
                  DC_ITEM=json.dumps(item))
if number == 10:
    os.environ["DC_AGE"] = str(spec["age"])
dates = spec.get("dates", item.get("dates", item.get("models", [])))
meta = spec.get("meta", {})
Path("digest02.cu").symlink_to(base.parents[1] / "pretraining/program/02-replay/digest02.cu")
native = item["kind"] == "native"
if number == 14:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
if native:
    run = (source / spec["run"]).resolve(strict=True)
    os.environ.update(DC_NATIVE_SHA=meta["native_sha256"],
                      DC_TEST_UUID=os.environ["CUDA_VISIBLE_DEVICES"])
    strict = item.get("line", "D") == "D"
    if strict or item.get("workspace"):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    else:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    for name in ("tokens.bin", "olmo", "scripts", "olmo_data", "tokenizers", "manifest.json"):
        target = run / name
        Path(name).symlink_to(target.resolve(strict=True))
    if item.get("line") != "W0":
        target = run / "step5000-unsharded"
        if not target.exists():
            target = run / "out/Reference" / target.name
        Path(target.name).symlink_to(target.resolve(strict=True))
    Path("lr-f64le.bin").symlink_to(base.parents[1] / "pretraining/reproducibility/lr-f64le.bin")
    sys.path.insert(2, str(run))

inputs = {}
for name, entry in spec["inputs"].items():
    file = source / entry["file"]
    size = file.stat().st_size
    pin = entry["sha256"]
    digest = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(8388608), b""):
            digest.update(block)
    if digest.hexdigest() != pin:
        sys.exit(f"SHA-256 mismatch for {name} ({file})")
    # Public Git blobs are verified again by the original reader.
    if len(name) == 40 and all(c in "0123456789abcdef" for c in name):
        pin = name
    elif name.startswith(("snap", "obs")) and name != "observation":
        pin = dict(entry, size=size)
    flags = os.O_RDONLY | (os.O_DIRECT if name.startswith("direct-") else 0)
    inputs[name] = [os.open(file, flags), pin]
Path("grant.json").write_text(json.dumps(dict(inputs=inputs, dates=dates, meta=meta)))

import torch as t
import historical as h
h.inputs, h.dates = inputs, dates
t.backends.cuda.matmul.allow_tf32 = False


def compact(a):
    if t.is_tensor(a):
        assert a.is_cuda
        return a.detach().contiguous().clone()
    if isinstance(a, dict):
        return {k: compact(v) for k, v in a.items()}
    if isinstance(a, (list, tuple)):
        return [compact(v) for v in a]
    return a


if native:
    if 21 <= number <= 24:
        result = h.boot(item)
        if number >= 22:
            import lab22
            result["executed"] = lab22.completed
            if "steps" in item and not result.get("unsupported"):
                assert lab22.completed == item["steps"]
    elif number == 10:
        h.boot([case])
        result = json.loads(Path("census.seal").read_bytes())
    else:
        import bench18
        h.boot(["native"])
        result = bench18.output
else:
    if number >= 25:
        t.set_grad_enabled(False)
    if number < 20:
        import common11
        common11.runstage()
        result = common11.output
    elif number == 20:
        import science20
        result = science20.execute(item)
    else:
        mod = importlib.import_module(mode + str(number))
        result = mod.run(item, inputs) if number <= 24 else mod.run(item)
if isinstance(result, tuple):
    result, tensors = result
    t.save(compact(tensors), "private.pt")
Path("result.json").write_text(json.dumps(result, allow_nan=False,
    default=lambda x: x.detach().tolist()) + "\n")
