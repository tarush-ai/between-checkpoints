#!/usr/bin/env bash
set -euo pipefail
# This script is dispatched only after both bare ledgers are checked.
for d in bare285 bare2500; do
    tail -1 "$d/ledger.jsonl" | grep -q '"complete": true'
done
cp dense3.py observe3.py
bash gate.sh 285 295 observed285 fixed > observed285.log 2>&1
bash gate.sh 2500 2502 observed2500 fixed > observed2500.log 2>&1
