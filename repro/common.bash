# Shared shell checks. Paths passed by the caller are relative to their current directory.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
train=$root/experiments/pretraining
studies=$root/experiments/after_run/organization
die() { echo "$*" >&2; exit 2; }
need() { for file in "$@"; do [[ -s "$file" ]] || die "Missing input: $file"; done; }
paths() {
    [[ -d $1 ]] || die "Missing input directory: $1"
    input=$(cd "$1" && pwd -P)
    output=$(python3 -c 'import pathlib,sys;print(pathlib.Path(sys.argv[1]).absolute())' "$2")
    [[ ! -e $output && ! -L $output ]] || die "Choose a new output directory: $output"
}
gpu() {
    [[ $(uname -s) == Linux ]] || die "Run the research code on a Linux CUDA host."
    command -v nvidia-smi >/dev/null || die "A visible NVIDIA GPU is required."
    python -c 'import torch; assert __debug__ and torch.cuda.is_available() and torch.cuda.device_count()==1, "Expose exactly one CUDA device"'
}
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 OLMO_TASK=model LOG_FILTER_TYPE=local_rank0_only
export PYTHONPATH="$root"
