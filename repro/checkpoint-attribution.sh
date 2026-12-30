#!/usr/bin/env bash
# §21. Activation and readout contributions with matched order and RMS-gain controls.
source "$(dirname "$0")/common.bash"
usage='checkpoint-attribution.sh INPUT NEW_OUTPUT
Use setup.sh analysis with CUDA PyTorch. Supply INPUT/calendar.pt (paired residuals,
head differences, gains, saved dates and continuous coverage as in repro/README.md).
Writes grid{40,80,240}.pt and .json with the original four-threshold comparison.'
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 2 ]] || die "$usage"
paths "$1" "$2"
need "$input/calendar.pt"
gpu
mkdir -p "$output"
cd "$output"
python "$studies/credit/calendar.py" "$input/calendar.pt"
