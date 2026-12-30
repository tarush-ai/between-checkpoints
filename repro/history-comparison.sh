#!/usr/bin/env bash
# §9. Compare feature recovery and same-site transfer at matched ages.
source "$(dirname "$0")/common.bash"
usage='history-comparison.sh INPUT NEW_OUTPUT spike|output [STEPS]
Use setup.sh diagnostics, patch, one CUDA GPU and the original matched checkpoints.
INPUT must contain cache/, reference/ and fresh.npy as described in repro/README.md.
STEPS defaults to 29052,29042. Use 0,8750 for the original baseline bridge.
Writes paired JSON in artifacts/dolma-transfer/strict-complete-v2 under NEW_OUTPUT.'
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 3 || $# == 4 ]] || die "$usage"
paths "$1" "$2"
case $3 in spike) job=spikes_run;; output) job=output_run;; *) die "$usage";; esac
export BC_STEPS=${4:-29052,29042}
[[ $BC_STEPS =~ ^[0-9]+(,[0-9]+)*$ ]] || die "$usage"
need "$input/reference/"{archive/manifest.json,verified.json} "$input/cache/"{panel.npy,vocab.json} "$input/fresh.npy"
if [[ $3 == spike ]]; then need "$input/cache/holdout.npy"; fi
if [[ $BC_STEPS == 0,8750 ]]; then need "$input/baseline/$3"{0,8750}.json; fi
python - "$input" "$root" <<'PY'
import csv,json,os,sys
from pathlib import Path
src,root=map(Path,sys.argv[1:])
refs=json.loads((src/'reference/archive/manifest.json').read_text())['refs']
main=next(csv.DictReader((root/'experiments/dolma/checkpoints.csv').open()))
paths=[src/'cache'/main['revision']/'tokenizer.json']
for step in os.environ['BC_STEPS'].split(','):
    if step not in refs:
        sys.exit(f'No paired checkpoint at W{step}')
    paths.extend([src/'cache'/refs[step]['local']/'model.safetensors',
                  src/'reference/archive/out/Reference'/f'step{step}-unsharded/model.pt'])
for path in paths:
    if not path.is_file():
        sys.exit(f'Missing input: {path}')
PY
gpu
command -v patch >/dev/null || die 'Install patch to stage the original numerical controls'
mkdir -p "$output"/{experiments,artifacts,logs,cache/outputs}
cd "$output"
cp -R "$root/experiments/dolma" experiments/
ln -s "$input/fresh.npy" experiments/dolma/batch1/
ln -s "$input/reference" .
for f in "$input/cache/"*; do
    if [[ ${f##*/} != outputs ]]; then ln -s "$f" cache/; fi
done
export BC_DOLMA_CACHE=$output/cache
src=$root/artifacts/dolma-transfer
mkdir artifacts/dolma-transfer
cp -R "$src/strict-complete-v2" artifacts/dolma-transfer/
patch -p1 < "$src/strict-followup/numerics.patch"
python "$src/strict-followup/worker.py" "$job"
if [[ $BC_STEPS == 0,8750 ]]; then
    ln -s "$input/baseline" .
    if [[ $3 == output ]]; then python "$src/strict-followup/tie_bridge.py"
    else python "$src/strict-followup/bridge.py" spike
    fi
fi
