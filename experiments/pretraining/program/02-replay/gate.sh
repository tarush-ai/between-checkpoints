set -eu
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OLMO_TASK=model LOG_FILTER_TYPE=local_rank0_only PYTHONPATH="$PWD"

torchrun --standalone --nproc-per-node 1 replay02.py "$@"
