#!/usr/bin/env bash
# §8. Two-endpoint decoder validation and mechanistic measurements, or the full public series.
source "$(dirname "$0")/common.bash"
usage='dolma-diagnostics.sh INPUT NEW_OUTPUT [endpoints|series]
Use setup.sh diagnostics, Python 3.11 and one CUDA GPU. Supply c4.gz and local model
folders named by revision from experiments/dolma/checkpoints.csv. endpoints uses main and
step29042-seed-default. series requires every default-seed revision including W2500.
Writes the original split, parity checks, sink and geometry arrays under cache/outputs.'
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 2 || $# == 3 ]] || die "$usage"
paths "$1" "$2"
mode=${3:-endpoints}
[[ $mode == endpoints || $mode == series ]] || die "$usage"
need "$input/c4.gz"
src=$root/experiments/dolma
while IFS=, read -r ref seed step tokens rev rest; do
    if [[ $ref == main || $ref == step29042-seed-default || ( $mode == series && $seed == default ) ]]; then
        need "$input/$rev/"{model.safetensors,config.json,tokenizer.json,tokenizer_config.json,special_tokens_map.json,generation_config.json}
    fi
done < "$src/checkpoints.csv"
gpu
mkdir -p "$output/cache"
cp -R "$src" "$output/dolma"
cd "$output/dolma"
export BC_DOLMA_CACHE="$output/cache"
python - "$input" "$mode" <<'PY'
import csv, json, sys
from pathlib import Path
from prepare import prepare, digest, cache
src = Path(sys.argv[1])
expected = json.loads(Path("inputs.json").read_text())
assert digest(src / "c4.gz") == expected["sha256"], "Wrong C4 shard"
(cache / "c4.gz").symlink_to(src / "c4.gz")
(cache / "c4.json").write_text(json.dumps({"sha": expected["revision"]}))
for row in csv.DictReader(open("checkpoints.csv")):
    rev = row["revision"]
    if (src / rev).is_dir() and not (cache / rev).exists():
        (cache / rev).symlink_to(src / rev)
prepare()
assert json.loads(Path("inputs.json").read_text()) == expected, "Panel drift"
import measure as m
with m.torch.inference_mode():
    if sys.argv[2] == "series":
        m.main()
    else:
        m.controls()
        ids = m.panel()
        for k in (29052, 29042):
            model = m.load(k)
            checks = m.qualify(model)
            m.torch.manual_seed(1713)
            records = m.geometry(model, ids[288:352, :64])
            records["sink_natural"] = m.torch.cat([m.sinks(model, b) for b in ids[288:, :64].split(32)])
            m.save(str(k), records)
            (m.out / f"{k}.json").write_text(json.dumps(checks, indent=2))
PY
