from dynamics import *
from trajectory import reader


def motion():
    a = get("spectrum")
    rows = []

    def weight(m, j):
        return m.layer(j % 16, "ff_out" if j >= 16 else "attn_out").flatten()

    ends = [Decoder(k) for k in (28750, 29042, 29052)]
    for i in sorted(set(a["start"]) - {None}):
        m = Decoder(grid[i])
        for j, b in enumerate(a["start"]):
            if b != i:
                continue
            w = weight(m, j)
            v = [weight(q, j) for q in ends]
            tv = np.array(a["tv"])[:, :, j]
            rows.append(
                dict(
                    index=j,
                    window=[grid[i - 1], grid[i]],
                    prior=tv[i - 1 :, i - 1 :].max(),
                    maximum=tv[i:, i:].max(),
                    movement=[(unit(w) - unit(t)).norm() for t in v],
                    relative=[(w - t).norm() / w.norm() for t in v],
                    scale=[t.norm() / w.norm() for t in v],
                    sorted=np.array(a["sorted_null"])[i:, j].mean(),
                    js=[a["js"][f"{grid[i]}-{k}"] for k in [28750, 29042, 29052]],
                )
            )
    save("windows", sorted(rows, key=lambda x: x["index"]))


def rerun():
    import dynamics

    dynamics.ref = np.load("t29052.npz")["reader"][:, 11, 0]
    X = torch.tensor(np.load("panel.npy"), dtype=torch.long)
    anchor = torch.tensor(get("anchor"))
    out = {}
    for k in [2500, 29042, 29052]:
        m = Decoder(k)
        batch = []
        for j, b in enumerate(X[1664:1920, :32].split(32)):
            import reserve_live as live

            batch.append(live.drift(m, b, seed=550 + j))
        a, b = [torch.cat(u, dim=axis).numpy() for u, axis in zip(zip(*batch), [0, 2])]
        z = depth(dict(logits=a, depth=b))
        _, _, s = reader(m, torch.cat([X[:8], X[1920:]]), anchor)
        z["signs"] = slopes(s.numpy())
        out[k] = z
        if k != 2500:
            z["adjusted"] = adjust(out[2500], z, 3)
            z["change"] = interval(z["net"] - out[2500]["net"], 3)
        save("reserve", out)
        print(k, flush=True)


if __name__ == "__main__":
    motion()
    rerun()
