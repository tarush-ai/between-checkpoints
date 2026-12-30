from dev import *


def limits():
    out = {}
    for s in grid:
        a = read(f"state{s}")["agree"]
        b = np.array(a["curves"])[0, :3]
        d = np.array(a["den"])
        out[s] = ci((b - 0.2 * d).T, 0.05 / (26 * 3))
    write("bounds", out)


def matched(f):
    a = read("alignment" + str(f))
    valid = a["valid"]
    peaks = np.array(a["peak"])
    z = np.full(36, -1)
    z[valid] = [grid.index(a["events"][j][1]) for j in valid]
    accuracy = np.array(a["acc"]).max(0)
    rng = np.random.default_rng(4527)

    def test(z):
        bins = {}
        for j in valid:
            bins.setdefault((j % 3, int(min(accuracy[j], 0.99999) * 10)), []).append(j)
        m = np.tile(z, (5001, 1))
        for J in bins.values():
            m[1:, J] = rng.permuted(m[1:, J], axis=1)
        n = sum(
            ((m[:, i::3] == m[:, j::3]) & (m[:, j::3] >= 0)).sum(1)
            for i, j in [(0, 1), (0, 2), (1, 2)]
        )
        return dict(
            count=n[0],
            expected=float(n[1:].mean()),
            adjustedP=min(1.0, float((n >= n[0]).mean() * 4)),
        )

    p = np.where(z >= 0, peaks, -1)
    delays = []
    for j in range(2, 36, 3):
        J = [
            i
            for i in [j - 1, j - 2]
            if i in valid and abs(accuracy[j] - accuracy[i]) <= 0.05
        ]
        if j in valid and J:
            delays.append(p[j] - p[J[0]])
    write("matched" + str(f), dict(onset=test(z), peak=test(p), peakDelay=delays))


def extra(s):
    m = Decoder(s)
    H = read(f"state{s}")["agree"]["order"]
    X, t = ids(
        [
            f"The {w}{u} {prep} the {d}"
            for w in words[176:]
            for prep in ["beneath", "above"]
            for d in ["gate", "gates"]
            for u in ["", "s"]
        ]
    )
    assert len(t.unique()) == 1
    direction = output(m)

    def collect(b, j=None):
        v = []
        ix = torch.arange(len(b)) ^ 1

        def hook(i, o, y, p, A, q, k, h, V):
            v.append(V[:, -1].clone())
            if j is not None and i == j // 12:
                u = slice(j % 12 * 32, j % 12 * 32 + 32)
                y[:, -1] = mlp(
                    m,
                    i,
                    h[:, -1]
                    + F.linear(
                        V[ix, -1, u] - V[:, -1, u], m.layer(i, "attn_out")[:, u]
                    ),
                )

        y = m(b, hook)[:, -1]
        return y * rms(y) @ direction * torch.tensor([1.0, -1.0]).repeat(len(b) // 2), v

    z = []
    cost = []
    e = []
    for b in X.split(128):
        y, v = collect(b)
        z.append(y)
        ix = torch.arange(len(b)) ^ 1
        cost.append(torch.stack([y - collect(b, j)[0] for j in [151, 186]], 1))
        err = []
        for k in [1, 2, 3, 4, 8]:
            x = m.w["wte.weight"][b[:, -1]]
            for i in range(16):
                a = v[i].view(len(b), 12, 32).clone()
                for j in H[:k]:
                    if j // 12 == i:
                        a[:, j % 12] = a[ix, j % 12]
                x = mlp(m, i, x + F.linear(a.flatten(1), m.layer(i, "attn_out")))
            val = x * rms(x) @ direction * torch.tensor([1.0, -1.0]).repeat(len(b) // 2)
            err.append((val + y[ix]).abs())
        e.append(torch.stack(err, 1))
    z = torch.cat(z)
    d = group((z + z[torch.arange(len(z)) ^ 1]).abs()).numpy()
    a = torch.cat(e).view(-1, 8, 5).mean(1).numpy()
    return (
        group(z > 0).numpy(),
        torch.cat(cost).view(-1, 8, 2).mean(1).numpy(),
        dict(
            n=len(d),
            acc=ci(group(z > 0)),
            err=a.mean(0) / d.mean(),
            bounds=ci(a - 0.2 * d[:, None], 0.05 / 20),
        ),
    )


if __name__ == "__main__":
    limits()
    matched(0)
    matched(1)
    results = {}
    for s in [7500, 8750, 29042, 29052]:
        a, c, results[s] = extra(s)
        if s == 7500:
            b, d = a, c
        if s == 8750:
            results["live"] = dict(acc=ci(a - b), cost=ci(c - d, 0.025))
        write("resolution", results)
