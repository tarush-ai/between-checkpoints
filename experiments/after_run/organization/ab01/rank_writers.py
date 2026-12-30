"""Cross-block ranks at one saved weight state, with all four original masks."""
import json
from pathlib import Path
import sys
import torch as t
import measures
import weights as w

t.backends.cuda.matmul.allow_tf32 = False
t.use_deterministic_algorithms(True, warn_only=True)
w.op = measures
w.dev = "cuda"
w.I = t.long
w.T = lambda x, dtype=t.float64: t.tensor(x, device=w.dev, dtype=dtype)
w.t = t
w.paired = lambda x, y: measures.ratio((x*y).sum(), x.norm()*y.norm())
w.g = t.Generator(device=w.dev).manual_seed(61981226)


def save(name, data, report):
    t.save(data, name + ".pt")
    Path(name + ".json").write_text(json.dumps(report, default=lambda x: x.tolist(), allow_nan=False))


w.publish = save
data = t.load(sys.argv[1], map_location=w.dev, weights_only=True)
k = int(data["step"])
assert k in w.rank_dates and data["eligible"].shape == (16, 1536)
w.ids = data["eligible"].flatten().nonzero().flatten()
assert len(w.ids) == 23521
w.blocks = w.ids // 1536
w.members = [t.where(w.blocks == i)[0] for i in range(16)]
w.focal = t.searchsorted(w.ids, w.T([8999, 24407], w.I))
w.targets()
assert w.ids[w.focal].tolist() == [8999, 24407]
assert w.ids[w.rival].tolist() == [11072, 13019]
w.axes = w.T([315, 343, 270], w.I)
w.trio = t.isin(t.arange(384, device=w.dev), w.axes)
frozen = ~w.trio
if k >= 2880:
    u = measures.unit(data["focal2880"].double())
    assert u.shape == (2, 384)
    q0 = u.prod(0).abs().masked_fill(w.trio, -1)
    frozen = ~w.trio & ~t.isin(t.arange(384, device=w.dev), q0.topk(16).indices)
if "rng" in data:
    w.g.set_state(data["rng"].cpu())
writers = data["writers"]
assert writers.shape == (23521, 384) and writers.dtype == t.float32
w.census(k, writers, frozen)
