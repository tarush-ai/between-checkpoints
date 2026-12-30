# Each wrapper restricts the study directories and identifies the needed inputs.
source "$(dirname "$0")/common.bash"
usage="$(basename "$0") STUDY CASE INPUT NEW_OUTPUT
$description
Allowed studies: $groups
Use setup.sh reference, one H100 NVL and a local inputs.json as described in repro/README.md.
Cases are keys in STUDY/cases.json or the stage names below for earlier studies.
$examples
Writes result.json, a run log and, for stages with downstream tensors, private.pt."
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 4 && " $groups " == *" $1 "* ]] || die "$usage"
case $1 in
    dc10) [[ $2 == D001 ]] || die "$usage";;
    dc11_13) [[ $2 == bend || $2 == flex ]] || die "$usage";;
    dc14_16) [[ $2 =~ ^(fit|split|junction|natural|neighbor|control|noise|pool|origin)[0-9]*$ ]] || die "$usage";;
    dc17) [[ $2 =~ ^(observe|lifetime|alias|mirror|under|census)$ ]] || die "$usage";;
    *) need "$studies/$1/cases.json";;
esac
paths "$3" "$4"
need "$input/inputs.json"
[[ -n ${CUDA_VISIBLE_DEVICES:-} ]] || die "Set CUDA_VISIBLE_DEVICES to one GPU"
gpu
p=$train/program
capacity=$p/systems-capacity/s1-r01
export PYTHONPATH="$root:$train/parity:$train:$p/02-replay:$p/production:$p/production/panel:$p/01-panel:$p/03-causal:$p/04-state:$capacity/panel-04:$capacity/r20-13:$capacity/continuity-06:$p/stimulus-population/x01-r01"
mkdir -p "$output"
cd "$output"
torchrun --standalone --nproc-per-node 1 "$studies/local.py" "$1" "$2" "$input" 2>&1 | tee run.log
