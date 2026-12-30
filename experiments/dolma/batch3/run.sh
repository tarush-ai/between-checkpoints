#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=..:../batch2
py=python
for stage in common grammar gsearch gfix finalg number sink people routing edges slotfix fvsearch transfer3 supplement randomfv compose article sound article_natural facts knowledge specific travel bridges audit verify
do
 echo "$stage"
 "$py" "$stage.py"
done
