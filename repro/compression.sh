#!/usr/bin/env bash
# §23. Precision and top-16 loss, one state at a time.
source "$(dirname "$0")/common.bash"
usage='compression.sh INPUT NEW_OUTPUT [state|series]
Use setup.sh analysis with CUDA PyTorch. Supply INPUT/panel.pt with D, C and eligible.
Include the original projection basis to compare the integer and low-rank controls.
Writes ranking.pt containing signed rosters, overlap and tie rates for one state.
series reads dates.json, eligible.pt, W<step>.pt and tile-runs0 through tile-runs4
and writes coding.pt with the full episode and roster comparison.'
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 2 || $# == 3 ]] || die "$usage"
paths "$1" "$2"
case ${3:-state} in
    state) need "$input/panel.pt"; program=one_state.py; data="$input/panel.pt";;
    series) need "$input/"{dates.json,eligible.pt,W0.pt,tile-runs{0..4}}; program=series.py; data="$input";;
    *) die "$usage";;
esac
gpu
mkdir -p "$output"
cd "$output"
python "$studies/../development/$program" "$data"
