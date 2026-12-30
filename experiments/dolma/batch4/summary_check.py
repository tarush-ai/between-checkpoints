from dev import *

for i in grid:
    if not (D / f"state{i}.json").exists():
        continue
    u = read(f"state{i}")["agree"]
    b = np.load(D / f"state{i}.npz")
    err = np.array(u["curves"])[0].mean(1) / np.mean(u["den"])
    sign = np.tile([1, -1], 512)
    w = np.stack(
        [b["native"], b["refit"], np.load(D / "state29052.npz")["refit"], b["shuffle"]]
    ).T
    print(
        i,
        np.round(((b["test"] @ w) * sign[:, None] > 0).mean(0), 3),
        u["order"][:4],
        np.round(err[:3], 3),
    )
