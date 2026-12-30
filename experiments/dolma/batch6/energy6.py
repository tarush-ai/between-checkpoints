from analyze import *


def directions(x):
    rng = np.random.default_rng(606)
    a = x[:, :80].reshape(-1, 384)
    labels = np.tile([-1.0, 1.0], 160)
    signs = np.stack([labels] + [rng.permutation(labels) for _ in range(16)])
    U = np.vstack([signs @ a, rng.normal(size=(16, 384))])
    return a.mean(0), U / np.linalg.norm(U, axis=1, keepdims=True)


def curves(b, r):
    key = f"{r}_{b}"

    def getx(z):
        return z["x" + key].reshape(2, 150, 2, 384).astype(float)

    frozen = directions(getx(state(29052)))
    rows = []
    for s in S:
        z = state(s)
        x = getx(z)
        g = z["g" + key].reshape(x.shape)[:, 80:].astype(float)
        y = z["e" + key].reshape(3, 2, 150, 2, 2)[:, :, 80:]
        margin = ((y[..., 0] - y[..., 1]) * [1, -1]).mean((1, 3))
        q = dict(
            step=s,
            loss=ci(margin[0] - margin[1], 156),
            sham=ci(margin[0] - margin[2], 156),
            excess=ci(margin[2] - margin[1], 156),
        )
        for name, (c, u) in zip(["refit", "frozen"], [directions(x), frozen]):
            acc = ((((x[:, 80:] - c) @ u[0]) * [-1, 1]) > 0).mean((0, 2))
            proj = ((g @ u.T) ** 2).mean((0, 2))
            oe = np.log2(384 * proj.mean(0) / (g * g).sum(-1).mean())
            q[name] = dict(
                acc=ci(acc),
                oe=oe,
                ce=oe[0] - oe[1:17].mean(),
                random=oe[0] - oe[17:].mean(),
            )
        rows.append(q)
    out = {}
    for mode in ["refit", "frozen"]:
        a = np.array([q[mode]["ce"] for q in rows])
        peaks = [j for j in range(5, len(S) - 2) if a[j] > max(a[j - 1], a[j + 1])]
        candidates = []
        for j in peaks:
            for k in peaks:
                if k <= j + 1:
                    continue
                l = j + 1 + np.argmin(a[j + 1 : k])
                candidates.append(
                    dict(
                        steps=[S[j], S[l], S[k]],
                        height=min(a[j], a[k]) - a[l],
                        minimum=min(
                            a[j], a[k], rows[j][mode]["random"], rows[k][mode]["random"]
                        ),
                        minloss=min(rows[j]["excess"][1], rows[k]["excess"][1]),
                    )
                )
        out[mode] = dict(
            minacc=min(q[mode]["acc"][0] for q in rows[4:]),
            peaks=[S[j] for j in peaks],
            pairs=candidates,
        )
    return dict(search=out, trajectory=rows)


if __name__ == "__main__":
    save("M065", {f"{r}_{b}": curves(b, r) for r in range(2) for b in [3, 7, 11]})
