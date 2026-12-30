"""Use stage.py only in a new working directory. Preserve the original order.npy."""

import hashlib
import json
from pathlib import Path
import numpy as np

ORDER = "13a5a14968c1a51010ec87d101ca61ed1e2ce92ed5c5a0ab4b55bcfd827faded"
PREFIX = "d75e25f9874fa58a20f0b9d42901d6fae28bffdfbc53624ffc31605f7b38703f"
MANIFEST = "708c05371b334a74e512e01b15f8b7baedd53f2e5528947aa67b5c6a09cb836d"
B = 4096
N = 29052 * 96


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inputs(root):
    assert sha(root / "manifest.json") == MANIFEST
    m = json.loads((root / "manifest.json").read_text())
    order = np.load(root / "order.npy")
    assert order.dtype == "<u4" and order.shape == (N,)
    assert hashlib.sha256(order).hexdigest() == ORDER
    assert len(m["paths"]) == 1033 and len(m["files"]) == 1031
    assert sum(m["files"][k][0] // B for k in m["paths"]) == 837476349
    assert len(m["refs"]) == 26 and all(
        len(r["tensors"]) == 99 for r in m["refs"].values()
    )
    return m, order


def pack(m, order, dest, data):
    positions = np.argsort(order)
    sorted_ids = order[positions]
    assert np.all(sorted_ids[1:] > sorted_ids[:-1])
    out = np.memmap(dest, mode="w+", dtype="<u2", shape=(len(order), B // 2))
    start = left = 0
    for name in m["paths"]:
        size = m["files"][name][0]
        end = start + size // B
        right = sorted_ids.searchsorted(end)
        source = data / name
        assert source.stat().st_size == size
        if right > left:
            values = np.memmap(
                source, mode="r", dtype="<u2", shape=(end - start, B // 2)
            )
            out[positions[left:right]] = values[
                sorted_ids[left:right].astype("int64") - start
            ]
        start, left = end, right
    assert left == len(order)
    out.flush()


if __name__ == "__main__":
    assert Path("data").is_dir() and not Path("tokens.bin").exists()
    m, order = inputs(Path("."))
    tmp = Path("packed.partial")
    pack(m, order, tmp, Path("data"))
    assert tmp.stat().st_size == 11423711232
    with tmp.open("rb") as f:
        assert hashlib.sha256(f.read(4718592)).hexdigest() == PREFIX
    digest = sha(tmp)
    tmp.rename("tokens.bin")
    Path("tokens.sha256").write_text(digest + "  tokens.bin\n")
    print("packed", digest, flush=True)
