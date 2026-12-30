#!/usr/bin/env bash
# §7. The three public endpoints, 128 WikiText articles, disjoint discovery and test halves.
source "$(dirname "$0")/common.bash"
usage='model-selection.sh HF_HOME NEW_OUTPUT [--fetch]  |  model-selection.sh --analyze SCOUT_OUTPUT NEW_OUTPUT
Use setup.sh scout and one 24 GB CUDA GPU. --fetch permits public Hugging Face downloads.
Writes per-model arrays, forward checks and clustered estimates in summary.json and summary.md.'
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
if [[ ${1:-} == --analyze && $# == 3 ]]; then
    paths "$2" "$3"
    need "$input/failures.json"
    gpu
    mkdir -p "$output"
    exec python "$root/scripts/analyze_scout.py" "$input" "$output"
fi
[[ $# == 2 || ( $# == 3 && $3 == --fetch ) ]] || die "$usage"
paths "$1" "$2"
export HF_HOME="$input"
if [[ ${3:-} == --fetch ]]; then unset HF_DATASETS_OFFLINE HF_HUB_OFFLINE TRANSFORMERS_OFFLINE; fi
gpu
mkdir -p "$output"
cd "$root"
python scripts/endpoint_scout.py "$output"
python scripts/analyze_scout.py "$output"
