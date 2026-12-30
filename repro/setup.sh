#!/usr/bin/env bash
# Install in an active, isolated environment. Supply an existing CUDA PyTorch installation.
source "$(dirname "$0")/common.bash"
usage='setup.sh scout | diagnostics | analysis | reference PATH_TO_OLMO_CHECKOUT'
case ${1:-} in
    -h|--help) echo "$usage"; exit 0;;
    scout) packages=(torch==2.6.0 transformers==4.51.3 ai2-olmo==0.6.0 datasets==3.5.0 safetensors==0.5.3 numpy==1.26.4 pyarrow==19.0.1 pandas==2.2.3);;
    diagnostics) packages=(torch==2.6.0 numpy==1.26.4 scipy tokenizers safetensors python-igraph leidenalg transformers==4.51.3 ai2-olmo==0.6.0 scikit-learn);;
    analysis) packages=(numpy==1.26.4 scipy==1.15.3 pytest safetensors);;
    reference)
        [[ $# == 2 ]] || die "$usage"
        need "$2/pyproject.toml"
        [[ $(git -C "$2" rev-parse HEAD) == 7094aab0448096f4994cae881edbd629d6c2f3de ]] || die "Wrong OLMo revision"
        python -c 'import sys; assert sys.version_info[:3]==(3,10,14), "Use CPython 3.10.14"'
        pins=$train/reproducibility/evidence/versions.txt
        constraints=$(mktemp)
        trap 'rm -f "$constraints"' EXIT
        grep -Ei '^(ai2-olmo-core|numpy|requests|packaging|ninja|einops|torch|triton|transformers|torchmetrics|wandb|huggingface_hub|setuptools|datasets|blake3)==' "$pins" > "$constraints"
        export PIP_CONSTRAINT=$constraints
        python -m pip install numpy requests packaging ninja einops
        packages=("$2[train]" torch==2.3.1 blake3 cupy-cuda12x==13.3.0 pytest
        'https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.9.post1/flash_attn-2.5.9.post1+cu122torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl');;
    *) die "$usage";;
esac
python -m pip install "${packages[@]}"
python -m pip check
