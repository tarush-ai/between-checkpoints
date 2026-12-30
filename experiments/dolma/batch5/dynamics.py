from live import *
from scipy.stats import t

grid = sorted(steps)


def interval(a, k=1):
    return ci(a, 0.025 / k)


def slopes(x):
    # [layer,stat,host,selection,unit]
    a, b, e, f, w, cl, ec, wc, fd, u, v, sign = x.transpose(1, 0, 2, 3, 4)
    # reference direction from training hosts, or endpoint for fixed set
    sign = sign[:, 0].copy()
    sign[:, 0] = ref[:, 0]

    def avg(z):
        return z.mean(1)

    out = {}
    for label, raw, null, den, clip, finite in [
        ("uniform", a, b, np.ones_like(w), cl, a),
        ("energy", e, f, w, ec, fd),
    ]:
        for j, sel in enumerate(["fixed", "local"]):

            def large(z):
                return (z[:, :, j] * sign[:, None, j]).mean(-1).T

            center = avg(raw)[:, j] / avg(den)[:, j]
            expected = sign[:, j]
            nz = avg(null)[:, j] / avg(den)[:, j]
            diff = (raw - null)[:, :, j]
            wt = den[:, :, j]
            # influence functions for ratios, hosts as clusters
            val = center - nz
            influence = (diff - wt * val[:, None]) / avg(den)[:, None, j] + val[:, None]
            estimates = (influence * expected[:, None]).mean(-1).T

            def concord(z):
                return (np.sign(avg(z)[:, j]) == expected).mean(-1)

            out[label + sel] = dict(
                excess=interval(estimates, 16 * 26 * 4),
                agree=concord(raw),
                null=concord(null),
                clip=concord(clip),
                finite=concord(finite),
                unit=interval(large(u - v), 16 * 26 * 4),
                negative=(center < 0).mean(-1),
                means=center,
                shuffle=nz,
            )
    return out


def depth(a):
    z = a["depth"].transpose(2, 1, 0)
    gain = z[:, :10].sum(-1)
    share = z[:, :10, 8:].sum(-1) / gain
    x = a["logits"]
    p = np.partition(x, -2, axis=1)
    margin = p[:, -1] - p[:, -2]
    net = share[:, 1:4] - (share[:, 4:7] + share[:, 7:10]) / 2
    return dict(share=share, gain=gain, net=net, margin=margin, profile=z.mean(0))


def adjust(x, y, k=78):
    diff = y["net"] - x["net"]
    d = y["margin"] - x["margin"]
    A = np.stack([np.ones(len(d)), d], 1)
    P = np.linalg.pinv(A)
    b = P @ diff
    resid = diff - A @ b
    h = (A * P.T).sum(1)
    se = np.sqrt((((resid / (1 - h[:, None])) * P[0, :, None]) ** 2).sum(0))
    rad = t.ppf(1 - 0.025 / (2 * k), len(d) - 2) * se
    return np.stack([b[0], b[0] - rad, b[0] + rad], 1)


if __name__ == "__main__":
    ref = np.load("t29052.npz")["reader"][:, 11, 0]
    sp = []
    d = {}
    s = {}
    logits = []
    norms = []
    motions = []
    for st in grid:
        a = np.load(f"t{st}.npz")
        sp.append(a["spec"])
        norms.append(a["norm"])
        motions.append(a["motion"])
        logits.append(torch.from_numpy(a["logits"]))
        d[st] = depth(a)
        s[st] = dict(metrics=slopes(a["reader"]), cos=a["cos"].mean(-1), core=a["core"])
    save("slopes", s)
    for st in grid:
        d[st]["adjusted"] = adjust(d[2500], d[st])
        d[st]["change"] = interval(d[st]["net"] - d[2500]["net"], 78)
    save("depth", d)
    sp = np.array(sp)
    tv = np.abs(sp[:, None] - sp[None]).sum(-1) / 2
    start = [
        next((i for i in range(21) if tv[i:, i:, j].max() <= 0.01), None)
        for j in range(32)
    ]
    print("onsets", start, flush=True)
    # all adjacent, regular 3-gap and qualifying spans
    spans = {}
    allpairs = {(i, i + g) for g in (1, 3) for i in range(26 - g)} | {
        (i, j) for i in start if i is not None for j in (23, 24, 25)
    }
    for i, j in sorted(allpairs):
        e = js(logits[i], logits[j]).numpy()
        spans[f"{grid[i]}-{grid[j]}"] = interval(e, 325)
    save(
        "spectrum",
        dict(
            start=start,
            tv=tv,
            norm=norms,
            motion=motions,
            js=spans,
            sorted_null=abs(
                sp - np.roll(sp.reshape(26, 2, 16, 384), 1, 2).reshape(sp.shape)
            ).sum(-1)
            / 2,
        ),
    )
