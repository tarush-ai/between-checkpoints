#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$(cd .. && pwd)"
py=python
for script in base groups confirm_group voting substitute more_votes natural choices subsets transfer poles modes sparse sparse_repair balance pp relp robust curve domains fixed_domains ood expanded reasoning worked axes more_axes semantics audit verify
do
 "$py" "$script.py"
done
