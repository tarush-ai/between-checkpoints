#!/usr/bin/env bash
# §§9–10. Original single-rank trainer and independent parity controls.
source "$(dirname "$0")/common.bash"
usage='pretraining.sh INPUT NEW_RUN [Reference|pack|parity|stage]
pretraining.sh RUN Replay|Warm|Middle|Tail|Plain
Use setup.sh reference, Linux H100 NVL and local NVMe. INPUT/olmo is the pinned Git checkout.
Reference uses INPUT/{tokens.bin,order.npy}. pack reads INPUT/data/ and builds both first.
parity compares FlashAttention backward on the first batch. stage assembles only.
Expected: out/Reference/records.jsonl and native saves. Replay adds the parity summaries.'
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 2 || $# == 3 ]] || die "$usage"
case $2 in
    Replay|Warm|Middle|Tail|Plain)
        [[ $# == 2 ]] || die "$usage"
        [[ -f $1/out/Reference/complete ]] || die "Missing complete Reference"
        need "$1/train_strict.py" "$1/tokens.bin" "$1/order.npy"
        if [[ $2 != Replay ]]; then need "$1/out/Replay/records.jsonl"; fi
        cd "$1"
        label=$2; gpu;;
    *)
        paths "$1" "$2"
        label=${3:-Reference}
        [[ -d $input/olmo/.git || -f $input/olmo/.git ]] || die "Missing OLMo checkout: $input/olmo"
        case $label in
            pack) [[ -d $input/data ]] || die "Missing local Dolma shards in $input/data";;
            parity) need "$input/tokens.bin";;
            Reference) need "$input/tokens.bin" "$input/order.npy";;
            stage) ;;
            *) die "$usage";;
        esac
        if [[ $label != stage ]]; then gpu; fi
        python3 "$train/reproducibility/assemble.py" "$input/olmo" "$output"
        cd "$output"
        if [[ $label == stage ]]; then exit 0; fi
        if [[ $label == pack ]]; then
            ln -s "$input/data" data
            python stage.py
            python pack.py
            label=Reference
        else
            ln -s "$input/tokens.bin" tokens.bin
            if [[ $label == Reference ]]; then ln -s "$input/order.npy" order.npy; fi
            sha256sum tokens.bin > tokens.sha256
        fi;;
esac
export PYTHONPATH="$PWD"
if [[ $label == parity ]]; then
    dd if=tokens.bin of=batch0.bin bs=393216 count=1
    unset CUBLAS_WORKSPACE_CONFIG
    torchrun --standalone --nproc-per-node 1 probe.py A --repeat 20 2>&1 | tee A.log
    torchrun --standalone --nproc-per-node 1 probe.py B --mode B 2>&1 | tee B.log
    exit 0
fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8
[[ ! -e out/$label ]] || die "Existing run: out/$label"
torchrun --standalone --nproc-per-node 1 train_strict.py "$label" 2>&1 | tee "$label.log"
[[ -f out/$label/complete ]] || die "Incomplete run: $label"
if [[ $label == Reference || $label == Replay ]]; then
    python reference_check.py "out/$label/records.jsonl"
fi
