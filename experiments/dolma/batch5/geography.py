from live import *

geo_frames = [
    "Dispatch received from {},",
    "Weather bulletin for {},",
    "Revised mailing list\n{}, {}\n{}, {}\n{},",
]


def us():
    chain = Path("../batch3/facts.py").read_text().split('"""')[1].splitlines()
    a = [
        (x, y)
        for x, y, z in (q.split("/") for q in chain)
        if one(y) and y.lower() not in x.lower()
    ]
    np.random.default_rng(564).shuffle(a)
    return a[: len(a) // 2 * 2]


def run(m):
    a = us()
    P = []
    Y = []
    tags = []
    for j, (x, y) in enumerate(a):
        u, v = a[j ^ 1]
        Y.append([token(y), token(v)])
        pr = [f.format(x) for f in geo_frames[:2]]
        for k in range(3):
            for order in [0, 1]:
                for swap in [0, 1]:
                    b, c = (v, y) if swap else (y, v)
                    xx, uu = (x, u) if k == 0 else (f"Rovik{j}", f"Rovik{j ^ 1}")
                    pr.append(
                        geo_frames[2].format(
                            *(uu, c, xx, b) if order else (xx, b, uu, c),
                            x if k != 1 else xx,
                        )
                    )
        for s in pr:
            ids5 = enc(s)
            P.append(ids5)
            tags.append(
                [len(ids5) - q for q, t in enumerate(ids5) if t in (token(y), token(v))]
            )
    L = Live(m, P)
    n = len(a)
    d = (
        m.w["ff_out.weight"][torch.tensor(Y)[:, 0]]
        - m.w["ff_out.weight"][torch.tensor(Y)[:, 1]]
    ) * m.w["ln_f.weight"]

    def gap(z):
        return (z.reshape(n, -1, 384) * rms(z.reshape(n, -1, 384)) * d[:, None]).sum(-1)

    top = (
        m.logits(L.out.view(n, 14, 384)[:, :2]).argmax(-1)
        == torch.tensor(Y)[:, 0, None]
    )
    out = dict(base=gap(L.out), top=top)
    # Remove final-query access to answer tokens, or equal count of preceding punctuation.
    for shift in [0, 1]:
        old = L.mask.clone()
        for j, row in enumerate(tags):
            if j % 14 >= 2:
                for t in row:
                    L.mask[j, -t - shift] = False
        out[["no_context", "sham"][shift]] = gap(L.run5())
        L.mask = old
    # Transfer change from other city's no-context retrieval. Restore matching query
    # computation using attention from the second order, controlling answer order.
    for layer5 in [7, 12]:
        for mode in ["store", "unrelated", "compute", "select", "wrong"]:

            def hook(i, v, ff):
                z = v.reshape(n, 14, -1).clone()
                if ff and i == 192 + layer5 and mode in ["store", "unrelated"]:
                    donor = torch.arange(n) ^ (1 if mode == "store" else 2)
                    if mode == "unrelated":
                        donor = (torch.arange(n) + 2) % n
                    z += (z[donor, 0] - z[:, 0])[:, None]
                if not ff and i == 12 * layer5:
                    for j in range(2, 6):
                        if mode == "compute":
                            z[:, j] = z[:, j + 4]
                        if mode == "select":
                            z[:, j] = z[:, j ^ 1]
                        if mode == "wrong":
                            z[:, j] = z[:, j + 8]
                return z.flatten(0, 1)

            out[mode + str(layer5)] = gap(L.run5(layer5, edit=hook))
    return out


if __name__ == "__main__":
    save("states", us())
    for st in sorted(steps):
        if not Path(f"us{st}.npz").exists():
            np.savez_compressed(f"us{st}", **run(Decoder(st)))
        print(st, flush=True)
