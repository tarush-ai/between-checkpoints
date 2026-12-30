#!/usr/bin/env bash
# §10. Original FP32 fixed panel at one native save, including the five edit controls.
source "$(dirname "$0")/common.bash"
usage='fixed-panel.sh INPUT NEW_OUTPUT [P5|P3]
Requires setup.sh reference and one H100 NVL. Supply an unsharded checkpoint, tokens.bin
and the local panel material in repro/README.md. Produces products, scores and edited
outputs in panel.pt. The panel package is not distributed.'
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 2 || $# == 3 ]] || die "$usage"
paths "$1" "$2"
mode=${3:-P5}
[[ $mode == P3 || $mode == P5 ]] || die "$usage"
need "$input/"{public.json,inputs.json,range-proof.json,design.json,tokens.bin} \
    "$input/checkpoint/"{config.yaml,model.pt} "$input/input/"{tokenizer.json,vocab.json} \
    "$input/recovered/"{result.json,package.json,short_batches.pt,deployment.pt,sealed.pt}
gpu
p=$train/program
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$train/parity:$p/production:$p/production/panel:$p/01-panel:$p/stimulus-population/x01-r01:$root"
mkdir -p "$output"
cd "$output"
ln -s "$input/"{inputs.json,public.json,range-proof.json,design.json,tokens.bin} .
cp "$p/production/panel/production.py" .
python - "$input" "$mode" <<'PY'
from pathlib import Path
from types import SimpleNamespace
import sys, torch
import deterministic, instrument
from olmo.model import OLMo

deterministic.configure()
torch.backends.cuda.matmul.allow_tf32 = False
src = Path(sys.argv[1])
material = instrument.load(src / "recovered", src / "input")
model = OLMo.from_checkpoint(src / "checkpoint", device="cuda").eval()
panel = instrument.Panel(SimpleNamespace(model=model), material)
torch.save(panel.acquire(sys.argv[2], audit=True), "panel.pt")
PY
