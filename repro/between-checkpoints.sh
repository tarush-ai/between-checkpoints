#!/usr/bin/env bash
# §1. Rank site 29 directly in one neuron’s complete fixed panel at W40–W60.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
exec python3 "$root/scripts/between_checkpoints.py" "$@"
