#!/usr/bin/env bash
# §§15–16. Rank B5U1319 and B15U1367 among all eligible cross-block pairs.
source "$(dirname "$0")/common.bash"
usage='writer-geometry.sh INPUT NEW_OUTPUT
Use setup.sh analysis and CUDA PyTorch on an H100. Supply INPUT/writers.pt containing
the FP32 writers, step, eligible mask and, from W2880 onward, focal2880.
Writes rank<W>.json and .pt for raw, trimmed, centered and early-frozen comparisons.'
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 2 ]] || die "$usage"
paths "$1" "$2"
need "$input/writers.pt"
gpu
mkdir -p "$output"
cd "$output"
export PYTHONPATH="$studies:$root"
python "$studies/ab01/rank_writers.py" "$input/writers.pt"
