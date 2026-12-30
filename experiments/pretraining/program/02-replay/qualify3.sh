#!/usr/bin/env bash
# Run inside the staged directory. Only run bare restarts, serially.
set -euo pipefail
test -f slice.bin
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,vbios_version --format=csv | tee hardware.csv
python - <<'PY'
import torch
p=torch.cuda.get_device_properties(0)
print(p)
assert torch.cuda.device_count()==1 and p.name=="NVIDIA H100 NVL"
assert p.multi_processor_count==132 and p.total_memory>95000*1024**2
PY
sha256sum bare3.py check02.py digest02.cu contract.py lr-f64le.bin gate.sh qualify3.sh > execution.sha256
cp bare3.py replay02.py
status=0
for pair in 285:295 2500:2502; do
    start=${pair%:*}
    stop=${pair#*:}
    name=bare$start
    test ! -e "$name"
    if ! bash gate.sh "$start" "$stop" "$name" > "$name.log" 2>&1; then
        status=1
        grep -E 'Error:|Mismatch:|GATE02' "$name.log" | tail -4 | cut -c1-300 || true
    fi
    if test -f "$name/ledger.jsonl"; then tail -3 "$name/ledger.jsonl" | cut -c1-300; else status=1; fi
done
exit "$status"
