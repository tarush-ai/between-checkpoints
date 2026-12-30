#!/usr/bin/env bash
# §§9–10,24. Qualification on the original fixed panel, not the production census.
source "$(dirname "$0")/common.bash"
usage='deterministic-replay.sh RUN NEW_OUTPUT [NATIVE_DIR]
Use setup.sh reference and a 132-SM H100 NVL. RUN from pretraining contains tokens.bin.
NATIVE_DIR defaults to RUN/out/Reference. Requires records.jsonl and native W285, W295, W2500.
Writes ledger.jsonl per run and observed responses.jsonl (11 and 3 states).'
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 2 || $# == 3 ]] || die "$usage"
paths "$1" "$2"
native=${3:-$input/out/Reference}
need "$native/records.jsonl" "$input/tokens.bin" "$input/manifest.json" "$input/scripts/ladder.py"
native=$(cd "$native" && pwd -P)
for k in 285 295 2500; do need "$native/step$k-unsharded/"{model,optim,train}.pt; done
src=$train/program/02-replay
gpu
(cd "$root" && sha256sum -c "$src/qualification.sha256")
mkdir -p "$output"
cd "$output"
cp "$src/"{bare3.py,check02.py,contract.py,digest02.cu,dense3.py,windows02.py,controls02.json,gate.sh,qualify3.sh,observed3.sh} .
cp "$train"/parity/{probe,deterministic}.py "$train/verify.py" "$train/reproducibility/"{lr-f64le.bin,reference_check.py,audit.json,native.json,step-sha256.bin} .
ln -s "$input/"{scripts,olmo,olmo_data,tokenizers,tokens.bin,manifest.json} .
ln -s "$native/"{records.jsonl,step285-unsharded,step295-unsharded,step2500-unsharded} .
dd if=tokens.bin of=slice.bin bs=393216 skip=8000 count=2
sha256sum -c <<'PINS'
343d875cf77e37ea6f1805e1b54f5ab2e2f1cf3f941cbad4221a545172f3cc2a  controls02.json
457b4990c8e660a12de910dca5e800dc4821feefe13a3b644523d6d2b7a9f7fd  slice.bin
106f57a11cab821f4a1114e716fea172ee50cc681afca9f0b6a2757eddacbd63  lr-f64le.bin
8eab2ca803781ca8a5041d141da21f9581a8629427aeb1e3e3444cdc4f865730  tokens.bin
PINS
python reference_check.py records.jsonl
python - <<'PY'
from reference_check import Verify, D
for k in (285, 295, 2500):
    Verify(k).boundary(D / f'step{k}-unsharded', k)
PY
bash qualify3.sh
bash observed3.sh
for d in bare285 bare2500 observed285 observed2500; do
    grep -q '"altered_rejected": true' "$d/ledger.jsonl"
    tail -1 "$d/ledger.jsonl" | grep -q '"complete": true'
done
[[ $(wc -l < observed285/responses.jsonl) == 11 && $(wc -l < observed2500/responses.jsonl) == 3 ]]
