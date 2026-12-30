#!/usr/bin/env bash
# Re-aggregate the published per-assay decisions and timings without any model files.
source "$(dirname "$0")/common.bash"
usage='reduce-measurements.sh INPUT NEW_OUTPUT [recurrence|calendar|systems|all]
§§9,14,25. INPUT is the checkout root, or another directory with the same table paths.
Requires setup.sh analysis and CUDA PyTorch. Writes JSON containing recurrence counts,
full and thinned dates or paired throughput estimates. No model state is needed.'
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 2 || $# == 3 ]] || die "$usage"
paths "$1" "$2"
mode=${3:-all}
case $mode in recurrence|calendar|systems|all) ;; *) die "$usage";; esac
if [[ $mode == all || $mode == recurrence ]]; then
    need "$input/artifacts/dolma-transfer/strict-followup/"{coverage.csv,decisions.json} \
        "$input/experiments/after_run/organization/dc25/tables/endpoint.csv"
fi
if [[ $mode == all || $mode == calendar ]]; then
    need "$input/experiments/after_run/assessment56/evidence/"{scores1,scores2,release}.csv
fi
if [[ $mode == all || $mode == systems ]]; then
    need "$input/experiments/after_run/organization/dc24/tables/"{blocks,lines}.csv
fi
gpu
mkdir -p "$output"
cd "$output"
export PYTHONPATH="$studies/dc32/site:$root" DC_WAVE_STAGE=audit DC_KEY=audit
python - "$input" "$mode" <<'PY'
import csv, json, sys
from pathlib import Path
import audit32

base = Path(sys.argv[1])
methods = base / "experiments/after_run"
transfer = base / "artifacts/dolma-transfer/strict-followup"
timing = methods / "organization/dc24/tables"
mode = sys.argv[2]

def table(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def save(name, value):
    Path(name + ".json").write_text(json.dumps(value, default=lambda x: x.tolist(), allow_nan=False))

if mode in ("all", "recurrence"):
    save("recurrence", audit32.original(dict(paired=table(transfer / "coverage.csv"),
        decisions=json.loads((transfer / "decisions.json").read_text()),
        dc25=table(methods / "organization/dc25/tables/endpoint.csv"))))
if mode in ("all", "calendar"):
    save("calendar", audit32.calendar({n: table(methods / f"assessment56/evidence/{n}.csv")
        for n in ("scores1", "scores2", "release")}))
if mode in ("all", "systems"):
    save("systems", audit32.systems(dict(blocks=table(timing / "blocks.csv"),
        systems=table(timing / "lines.csv"))))
PY
