#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=..:../batch3
p=python
if [ "${1:-}" = verify ]; then
 exec "$p" verify.py
fi
for f in base reference repair_ref people4 arithmetic heuristics more_math division geometry donor; do
 "$p" "$f.py"
done
# Force complete CPU remeasurement even if saved per-state results are present.
for f in dev features repair_loss; do
 BATCH4_REPLAY=1 "$p" "$f.py"
done
BATCH4_REPLAY=1 "$p" compare.py
"$p" stats4.py
"$p" calibration.py
"$p" resolution.py
"$p" live4.py
"$p" locations.py
"$p" verify.py
