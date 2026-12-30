"""Reproduce the packed sequence order before strict/pack.py reads local shards."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np


m = json.load(open("manifest.json"))
start = time.time()
B = 4096
N = 29052 * 96
ends = np.cumsum([m["files"][k][0] // B for k in m["paths"]])
idx = np.arange(ends[-1], dtype=np.uint32)
np.random.Generator(np.random.PCG64(6198)).shuffle(idx)
order = idx[:N].copy()
del idx
assert (
    hashlib.sha256(order).hexdigest()
    == "13a5a14968c1a51010ec87d101ca61ed1e2ce92ed5c5a0ab4b55bcfd827faded"
)
np.save("order.npy", order)
print(len(order), ends[-1], hashlib.sha256(order).hexdigest(), order[:5], flush=True)
