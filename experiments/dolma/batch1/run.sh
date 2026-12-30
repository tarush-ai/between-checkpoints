#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$(cd .. && pwd)"
for name in common lexical_test position induction spikes agreement outputs entropy_repair channels live sensitivity verify
do
  python "$name.py"
done
