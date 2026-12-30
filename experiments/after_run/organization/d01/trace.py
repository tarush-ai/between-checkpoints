"""Retrospective frozen cohort, differential decomposition, rendering coordinates from CUDA summaries."""


def trace(k, ref, case):
    p = loadpart("base" + str(k))
    assert t.equal(ref, p["types"])
    r = unpack(loadpart("core" + str(k)))
    r.update(unpack(loadpart("extra" + str(k))))
    m = loadpart("matched" + str(k))
    controls = unpack(m)
    first = p["first"]
    G = p["groups"]
    exc = p["exception"]

    def types(y):
        return combine(G, y)

    def sign(d, name, q=2):
        return [d[label(name, q, s)] for s in [1, -1]]

    def mid(d, name, key="gain", q=2):
        u, v = sign(d, name, q)
        return (u[key] + v[key]) / 2

    def slope(d, name, key="z", q=2):
        u, v = sign(d, name, q)
        return (u[key] - v[key]) / (u["dose"] - v["dose"])

    x, L, R = p["x"], p["L"], p["R"]
    e, f, a = p["e"], p["f"], p["a"]
    v, g = p["v"], p["grad"]
    h2 = dot(x, x) + 384e-6
    u, b = ((x @ R.T) * (384 / h2).sqrt()[:, None]).unbind(1)
    sig = b.sigmoid()
    weighted = L * (scale(R[0], b * sig) + scale(R[1], u * sig * (1 + b * (1 - sig))))
    raw = scale(weighted, (384 / h2).sqrt())
    den = -scale(x, dot(raw, x) / h2)
    close(raw + den, g)

    def decomp(direction):
        return t.stack(
            [dot(q, direction) for q in [raw, den, p["gradUp"], g - p["gradUp"], g]], 1
        )

    def terms(d):
        return means(decomp(d), [first, first & case, first & ~case, exc])

    writer = e + p["ratio"] * f
    comp = {
        n: terms(d)
        for n, d in dict(
            fore=e,
            background=v,
            joint=e + v,
            writer=writer,
            adjusted=e + m["adapt"],
            along=scale(f, v @ f),
            across=v - scale(f, v @ f),
            plus=e + 0.656 * f,
        ).items()
    }

    def signed_energy(x, y, mask):
        u = center(x[mask])
        w = center(y[mask])
        return t.stack(
            [
                dot(u + w, u + w).sum() / dot(u, u).sum(),
                pool(center(a[mask]), center(p["z"][mask])),
                pool(center(a[mask]), center((p["y"].double() @ e)[mask])),
            ]
        )

    energy = t.stack(
        [
            signed_energy(x[:, trio], scale(e[trio], p["L"] * p["s"]), mask)
            for mask in [first | ~first, first, ~case, first & ~case]
        ]
    )
    det = 1 + p["A"] + p["B"]
    weight = norm(center(x[:, trio])).square()
    delta = (
        slope(r, "parallel", "outE") + p["ratio"] * slope(r, "parallel", "outF")
    ) / (1 + p["ratio"].square())
    focus = (
        slope(r, "parallel", "focusE") + p["ratio"] * slope(r, "parallel", "focusF")
    ) / (1 + p["ratio"].square())
    X = G[p["types"]]
    metric = t.stack(
        [
            b,
            u,
            p["s"],
            a,
            p["A"],
            p["B"],
            det,
            focus,
            delta,
            slope(r, "joint"),
            slope(controls, "trimmed"),
            X @ r["mean"]["gain"],
            X @ r["zero"]["gain"],
            X @ mid(r, "joint"),
            X @ mid(r, "cancel"),
            X @ mid(controls, "plus"),
            X @ r["erase"]["gain"],
        ],
        1,
    )
    subgroup = dict(
        n=case.sum(),
        types=(first & case).sum(),
        intersection=(exc & case).sum(),
        share=weight[case].sum() / weight.sum(),
        negative=(first & case & (det < 0)).sum(),
        finite=(first & case & (delta < 0)).sum(),
        metrics=means(metric, [first & case, first & ~case]),
        low=metric[first & case].amin(0),
        high=metric[first & case].amax(0),
    )
    # Evaluate the claimed switch for scored successors vs distributional proximity.
    triple = (
        (types(mid(r, "e")) < 0)
        & (types(mid(r, "v")) < 0)
        & (types(mid(r, "joint")) > 0)
    )
    switch = (types(mid(r, "cancel")) > 0) & (types(mid(controls, "plus")) < 0)
    joint = types(mid(r, "joint"))
    KL = types(mid(r, "joint", "klGain"))
    outcome = dict(
        both=(triple & switch).sum(),
        switch=switch.sum(),
        triple=triple.sum(),
        kl=(KL > 0).sum(),
        disagree=((joint > 0) != (KL > 0)).sum(),
        harmful=detail(joint[joint < 0]) if (joint < 0).any() else None,
        signPlus=(types(r["joint2p"]["gain"]) > 0).sum(),
        signMinus=(types(r["joint2m"]["gain"]) > 0).sum(),
        bothSigns=(
            (types(r["joint2p"]["gain"]) > 0) & (types(r["joint2m"]["gain"]) > 0)
        ).sum(),
        clampCost=detail(types(mid(r, "joint", "cost") + mid(r, "joint"))),
        freeCost=detail(types(mid(r, "joint", "cost"))),
        rescue=detail(joint),
        labelRange=dist(
            (
                r["mean"]["gain"].masked_fill(~(G > 0), -t.inf).amax(1)
                - r["mean"]["gain"].masked_fill(~(G > 0), t.inf).amin(1)
            )[(G > 0).sum(1) > 1]
        ),
    )
    # Magnitudes relative to measured error, equal-energy comparison and real donors on signed scales.
    donor = {}
    for assignment in ["near", "random"]:
        j = p[assignment]
        aa = p["a"][j] - a
        for side in ["", "S", "R", "T"]:
            fore = assignment + ("R" if side in ("R", "T") else "") + "10"
            bg = assignment + side + "01"
            complete = assignment + side + "11"
            t0, b0, c0 = [r[n] for n in (fore, bg, complete)]
            choice = first & ~exc & ~exc[j]
            ori = aa if side in ("", "S") else -aa
            d = c0["z"] - t0["z"] - b0["z"]
            donor[assignment + side] = dict(
                ordinary=t.stack(
                    [
                        pool(ori[choice], z[choice])
                        for z in (
                            t0["z"],
                            c0["z"] - b0["z"],
                            b0["z"],
                            c0["z"] - t0["z"],
                            d,
                            c0["z"],
                        )
                    ]
                ),
                n=choice.sum(),
                lever=ori[first].square().max() / ori[first].square().sum(),
                distance=dist(types(c0["nnRatio"])),
                amp=dist(ori[first].abs()),
                interaction=detail(types(d * ori.sign())),
                label=detail(types(c0["gain"])),
            )
    # Descriptive SVG coordinates generated here so the offline reader only displays evidence.
    qnum = T([128, 32, 8, 2])

    def pts(x, y, lo, hi):
        return t.stack([x, 194 - 160 * (y - lo) / (hi - lo)], 1)

    dose = {}
    for name in ["joint", "e", "f", "v"]:
        y = t.stack([types(mid(r, name, q=q)).mean() for q in [128, 32, 8, 2]])
        dose[name] = y
    top = t.stack(list(dose.values())).abs().max()
    chart = dict(
        dose={n: pts(T([60, 200, 340, 480]), y, -top, top) for n, y in dose.items()},
        bound=top,
    )
    arms = ["neg", "e", "flat", "parallel", "cancel", "one"]
    series = t.stack(
        [
            t.stack([types(slope(r, n, key)).mean() for n in arms])
            for key in ["z", "focusE", "outE", "outF"]
        ]
    )
    lo = t.floor(series.min())
    hi = t.ceil(series.max())
    chart.update(
        lines=t.stack(
            [
                pts(
                    50 + (T([-0.656, 0, 0.335, 0.410, 0.656, 1]) + 0.656) * 440 / 1.656,
                    y,
                    lo,
                    hi,
                )
                for y in series
            ]
        ),
        limits=t.stack([lo, hi]),
        zero=194 + 160 * lo / (hi - lo),
    )
    bins = T(
        [-0.1, -0.01, -0.001, -0.0001, -0.00001, 0, 0.00001, 0.0001, 0.001, 0.01, 0.1]
    )

    def bars(x):
        n = (t.bucketize(x, bins)[:, None] == ar(12)).sum(0)
        return t.stack([42 + ar(12) * 39, 194 - n * 1.6, n * 1.6, n], 1)

    chart["bars"] = {
        n: bars(types(mid(d, v)))
        for n, d, v in [
            ("joint", r, "joint"),
            ("cancel", r, "cancel"),
            ("radius", controls, "plus"),
            ("e", r, "e"),
            ("v", r, "v"),
        ]
    }
    return dict(
        subgroup=subgroup,
        terms=comp,
        energy=energy,
        outcome=outcome,
        donor=donor,
        chart=chart,
    ), metric


def main():
    p = loadpart("base22320")
    case = (1 + p["A"] + p["B"]) < 0
    assert (case & p["first"]).sum() == 3
    rows = []
    for k in sorted(req["anchors"]):
        result, row = trace(k, p["types"], case)
        rows.append(row)
        publish("trace" + str(k), dict(metric=row), dict(W=k, **result))
    tab = t.stack(rows)

    def path(y):
        return t.stack([60 + ar(7) * 88, 62 - 145 * y], 1)

    chart = dict(
        joint=path(tab[:, p["first"], 9].mean(1)),
        adjusted=path(tab[:, p["first"], 10].mean(1)),
    )
    publish(
        "trajectory", dict(case=case), dict(chart=chart, days=sorted(req["anchors"]))
    )
