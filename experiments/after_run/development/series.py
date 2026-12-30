"""Replay the coding and episode portion of cellrun on the original ordered panel."""
from pathlib import Path
import json
import sys
import torch as t
import precision as p
import mcells as m

root = Path(sys.argv[1])
p.N = 29053
p.I = t.long
p.vis = json.loads((root / "dates.json").read_text())
p.T = lambda x, dtype=t.float64: t.tensor(x, device="cuda", dtype=dtype)
p.ar = lambda n: t.arange(n, device="cuda")
assert p.vis == sorted(set(p.vis)) and len(p.vis) == 25265
assert p.vis[0] == 0 and p.vis[-1] == 29052
p.arr = lambda name, dtype: t.frombuffer(bytearray((root / name).read_bytes()), dtype=dtype).cuda()
mask = t.load(root / "eligible.pt", map_location="cuda", weights_only=True)
assert mask.shape == (16, 1536) and mask.sum() == 23521
p.set_population(mask)
m.set_population(p.ids)
hist = t.empty((len(p.vis), 5, 5, 256), device="cuda", dtype=t.int16)
obs = []
for row, k in enumerate(p.vis):
    data = t.load(root / f"W{k}.pt", map_location="cuda", weights_only=True)
    lex, copy = data["D"], data["C"]
    assert lex.shape == (64, 23521) and copy.shape == (32, 23521)
    assert lex.dtype == copy.dtype == t.float32
    lex, copy = lex.double(), copy.double()
    if k == 0:
        d0 = m.difference(lex, copy)
        basis = t.linalg.eigh(d0 @ d0.T).eigenvectors.flip(1)
    q = m.codes(lex, copy, basis[:, :8])
    chosen, over, tie = m.choose(q)
    hist[row] = chosen
    ratio = (q-q[:1]).square().sum((1,2))/q[0].square().sum()
    obs.append(t.cat([over, tie, ratio[:, None]], 1))
episodes = [t.stack([p.events(hist[:, method, j], j) for j in range(5)]) for method in range(5)]
assert t.equal(episodes[0][:, 0], p.T([161057, 167889, 168119, 168089, 140892], p.I))
assert (episodes[0][:, :5] == episodes[0][:, :1]).all()
t.save(dict(episodes=episodes, roster=t.stack(obs).mean(0)), "coding.pt")
