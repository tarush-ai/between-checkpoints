#!/usr/bin/env bash
# §13. Direct fixed-address intervention on Ai2's public Dolma endpoint.
source "$(dirname "$0")/common.bash"
usage='public-deletions.sh INPUT NEW_OUTPUT
Use the analysis environment with one CUDA GPU and the pinned model.safetensors in INPUT.
Recomputes intact and broken-key deletion effects at three addresses on two banks of
256 pairs. Writes effects.csv in nats and logits. No Reference files or network access.'
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 2 ]] || die "$usage"
paths "$1" "$2"
need "$input/model.safetensors"
gpu
mkdir -p "$output"
cd "$output"
export PYTHONPATH="$studies/dc32/site:$root" DC_WAVE_STAGE=replicate DC_KEY=replicate
python - "$input/model.safetensors" <<'PY'
import csv
import os
import sys
import torch
import replicate32 as study

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_grad_enabled(False)
pin = study.pins[29052]["sha"]
with open(sys.argv[1], "rb") as weights:
    if os.fstat(weights.fileno()).st_size != study.pins[29052]["size"]:
        sys.exit("Expected the W29052 Dolma 60M model.safetensors. Check the download.")
    study.h.inputs = {pin: (weights.fileno(), pin)}
    model = study.public(29052)  # Checks the file digest, dtype, shape and physical vocabulary.
assert study.retrospective == {9: 105, 11: 1399, 13: 576}
effects = study.fixed_deletions(model)
assert effects.shape == (2, 3, 4, 2) and effects.isfinite().all()
with open("effects.csv", "x", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["history", "bank", "site", "unit", "families", "intact", "broken", "interaction", "se"])
    print("Site      Intact minus broken deletion cost (nats)")
    print("                Bank 1        Bank 2")
    for j, (layer, neuron) in enumerate(study.retrospective.items()):
        site = f"B{layer}U{neuron}"
        print(f"{site:<9} {effects[0,j,2,0]:+12.8f} {effects[1,j,2,0]:+13.8f}")
        for bank in range(2):
            for column, unit in enumerate(("nat", "logit")):
                writer.writerow(["Ai2", bank + 1, site, unit, 256, *effects[bank,j,:,column].tolist()])
PY
