from geography import us
from dynamics import *
from live import Live

capital_frames = [
    "Our office is in {},",
    "Today’s forecast for {},",
    "Address book\n{}, {}\n{}, {}\n{},",
]


def run(m, facts):
    n = len(facts)
    P = []
    Y = []
    for i, (x, y) in enumerate(facts):
        u, v = facts[i ^ 1]
        Y.append([token(y), token(v)])
        P.extend([fmt.format(x) for fmt in capital_frames[:2]])
        for a, b in [(x, u), ("Mavik" + str(i), "Mavik" + str(i ^ 1))]:
            for k in range(2):
                for p, q in [(y, v), (v, y), ("unknown", "unknown")]:
                    P.append(
                        capital_frames[2].format(
                            *(b, q, a, p) if k else (a, p, b, q), a
                        )
                    )
    L = Live(m, list(map(enc, P)))
    Y = torch.tensor(Y)
    d = (m.w["ff_out.weight"][Y[:, 0]] - m.w["ff_out.weight"][Y[:, 1]]) * m.w[
        "ln_f.weight"
    ]

    def score(z):
        return (z * rms(z) * d[:, None]).sum(-1)

    x = L.out.view(n, 14, 384)
    base = score(x)
    known = (m.logits(x[:, :2]).argmax(-1) == Y[:, 0, None]).all(1)
    patches = []
    for i in [7, 12]:

        def hook(k, z, ff):
            if k != 12 * i:
                return z
            z = z.view(n, 14, 384).clone()
            # duplicate the conflict recipient, replay separately for each donor
            z[:, [3, 6]] = z[torch.arange(n) ^ swap, src][:, None]
            return z.flatten(0, 1)

        for src in [0, 2, 8]:
            for swap in [0, 1]:
                patches.append(score(L.run5(i, edit=hook).view(n, 14, 384))[:, [3, 6]])
    return dict(base=base, known=known, patch=torch.stack(patches, 1))


def stats5(a):
    x = a["base"]
    p = a["patch"]
    known = a["known"]

    def c(i):
        return x[:, [i, i + 3]].mean(1)

    f = x[:, [3, 6]]
    bad = (f < 0) & known[:, None]
    row = dict(
        memory=c(4) - c(10),
        ctx=(c(2) - c(3)) / 2,
        novel=(c(8) - c(9)) / 2,
        prior=x[:, :2].mean(1),
        conflict=-c(3),
        known=known.astype(float),
        cueLoss=c(3) - c(9),
        evidenceLoss=c(4) - c(3),
        supply=c(2) - c(4),
        supplyFix=((c(4) < 0) & (c(2) > 0)).astype(float),
        fail=bad.mean(1),
    )
    for j in range(0, 12, 2):
        row["rescue" + str(j)] = (
            ((p[:, j] > 0) & bad).astype(float) - ((p[:, j + 1] > 0) & bad)
        ).mean(1)
    return {k: v.reshape(-1, 2).mean(1) for k, v in row.items()}


if __name__ == "__main__":
    a = [
        (z, y)
        for x, y, z in (
            q.split("/")
            for q in Path("../batch3/facts.py").read_text().split('"""')[1].splitlines()
        )
        if one(y) and y.lower() not in z.lower() and z not in dict(us())
    ]
    a = a[: len(a) // 2 * 2]
    save("capitals", a)
    all5 = {}
    for st in grid:
        path = Path(f"cap{st}.npz")
        if not path.exists():
            np.savez_compressed(path, **run(Decoder(st), a))
        all5[st] = stats5(np.load(path))
        print(st, flush=True)
    save(
        "capital",
        {
            st: {
                k: [
                    ci(v),
                    interval(v, 26 * len(row)),
                    interval(v - all5[29052][k], 325 * len(row)),
                ]
                for k, v in row.items()
            }
            for st, row in all5.items()
        },
    )
