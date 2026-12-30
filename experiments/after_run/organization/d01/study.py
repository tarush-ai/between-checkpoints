"""Aggregate sealed private measurements. No model, readout or raw text access."""


def analyze(k):
    p = loadpart("base" + str(k))
    rows = unpack(loadpart("core" + str(k)))
    extra = unpack(loadpart("extra" + str(k)))
    assert not set(rows) & set(extra)
    rows.update(extra)
    G = p["groups"]
    ms = getms(p)
    first = p["first"]
    exc = p["exception"]
    normal = first & ~exc
    fold = p["fold"]

    def types(x):
        return combine(G, x)

    def av(x):
        return types(x).mean(0)

    def foldmeans(x):
        return t.stack([x[first & (fold == f)].mean(0) for f in range(5)])

    def pooled(x, y):
        a, b = types(x), types(y)
        bidx = samples(len(a))
        return dict(
            all=pool(x, y),
            type=pool(a, b),
            ordinary=pool(x[normal], y[normal]),
            trim=pool(x[p["trim"]], y[p["trim"]]),
            ci=interval(div((a * b)[bidx].sum(1), a.square()[bidx].sum(1))),
            ties=(a == 0).sum(),
        )

    def signed(tag, q):
        a, b = [rows[label(tag, q, s)] for s in (1, -1)]
        denominator = a["dose"] - b["dose"]
        m = {
            n: (a[n] - b[n]) / denominator
            for n in [
                "z",
                "truth",
                "pred",
                "viaUp",
                "focusE",
                "focusF",
                "outE",
                "outF",
                "clampE",
                "clampF",
                "da",
                "df",
                "up",
                "gate",
                "dr",
            ]
        }
        m.update(eps=(a["eps"] + b["eps"]) / denominator)
        for key in [
            "gain",
            "klGain",
            "rankGain",
            "cost",
            "move",
            "flip",
            "rest",
            "norm",
            "nnRatio",
            "energyE",
            "energyOther",
            "clampmove",
        ]:
            m[key] = (a[key] + b[key]) / 2
        m["odd"] = (a["gain"] - b["gain"]) / 2
        return m

    def behavior(row):
        return t.stack(
            [
                av(row[v])
                for v in (
                    "gain",
                    "klGain",
                    "rankGain",
                    "cost",
                    "move",
                    "flip",
                    "rest",
                    "norm",
                    "nnRatio",
                    "energyE",
                    "energyOther",
                    "clampmove",
                )
            ]
        )

    def hist(x):
        x = types(x)
        bins = T(
            [
                -0.1,
                -0.01,
                -0.001,
                -0.0001,
                -0.00001,
                0,
                0.00001,
                0.0001,
                0.001,
                0.01,
                0.1,
            ]
        )
        return (t.bucketize(x, bins)[:, None] == ar(12)).sum(0)

    curves = {}
    records = {}
    for tag in [
        "e",
        "f",
        "v",
        "joint",
        "half",
        "flat",
        "parallel",
        "cancel",
        "neg",
        "one",
        "v377",
        "along",
        "across",
        "shuf",
        "equal",
        "sphere",
        "angle",
    ]:
        for q in [128, 32, 8, 2]:
            if label(tag, q, 1) not in rows:
                continue
            m = signed(tag, q)
            records[tag + str(q)] = m
            if k == 29052:
                continue  # curves29052 sealed in dx1798161222695378000
            x = m["z"]
            key = tag + str(q)
            curves[key] = dict(
                z=means(x, ms),
                type=detail(types(x)),
                out=means(m["outE"], ms),
                normal=x[normal].mean(),
                special=x[exc].mean(),
                native=av(
                    t.stack(
                        [
                            m[v]
                            for v in [
                                "truth",
                                "pred",
                                "viaUp",
                                "focusE",
                                "focusF",
                                "outE",
                                "outF",
                                "clampE",
                                "clampF",
                                "da",
                                "df",
                                "up",
                                "gate",
                                "dr",
                            ]
                        ],
                        1,
                    )
                ),
                slopes=t.stack(
                    [means(m[v], ms) for v in ["focusE", "focusF", "outE", "outF"]]
                ),
                err=t.stack(
                    [
                        av(m["eps"]),
                        m["eps"].max(),
                        av((x - m["truth"]).abs()),
                        av((m["truth"] - m["pred"]).abs()),
                    ]
                ),
                unresolved=(types(x).abs() <= types(m["eps"])).sum(),
                gain=detail(types(m["gain"])),
                effects=behavior(m),
                hist=hist(m["gain"]),
                fold=foldmeans(x),
                step=dist(types(m["nnRatio"])),
                positive=av(rows[label(tag, q, 1)]["gain"]),
                negative=av(rows[label(tag, q, -1)]["gain"]),
            )
    if curves:
        publish(
            "curves" + str(k),
            dict(means=t.stack([v["effects"] for v in curves.values()])),
            dict(W=k, curves=curves),
        )
    a, b = p["A"], p["B"] / p["ratio"]
    roots = t.stack([-a / b, -(1 + a) / b], 1)

    def switches(q):
        z = t.stack(
            [
                records[n + str(q)]["z"]
                for n in ["neg", "e", "flat", "parallel", "cancel", "one"]
            ],
            1,
        )
        err = t.stack(
            [
                records[n + str(q)]["eps"]
                for n in ["neg", "e", "flat", "parallel", "cancel", "one"]
            ],
            1,
        )
        crosses = lambda x: ((x > err).any(1) & (x < -err).any(1))
        one, two = crosses(z), crosses(1 + z)
        both = one & two
        return dict(
            all=means(z, ms),
            types=t.stack([one[first].sum(), two[first].sum(), both[first].sum()]),
            fail=means(a, [first & ~both]) if (first & ~both).any() else None,
            fold=foldmeans(both.double()),
            full=means(
                t.stack(
                    [
                        records[n + str(q)]["outE"]
                        for n in ["neg", "e", "flat", "parallel", "cancel", "one"]
                    ],
                    1,
                ),
                ms,
            ),
        )

    def contrast(name):
        m = rows[name]
        return dict(
            type=detail(types(m["gain"])),
            ordinary=types(m["gain"])[~exc[p["reps"]]].mean(),
            host=m["gain"].mean(),
            effects=behavior(m),
            hist=hist(m["gain"]),
            rms=dist(types(m["dr"])),
            readers=av(t.stack([m["up"], m["gate"], m["raw"]], 1)),
            peak=m["z"].abs().max(),
            z=detail(types(m["z"])),
            special=m["z"][exc].mean(),
            clean=av(m["kl"]),
            clamp=av(m["clampkl"]),
        )

    def repeat(x):
        mask = G > 0
        low = x.masked_fill(~mask, t.inf).amin(1)
        high = x.masked_fill(~mask, -t.inf).amax(1)
        active = mask.sum(1) > 1
        return t.stack(
            [
                active.sum(),
                ((low < 0) & (high > 0)).sum(),
                (high - low)[active].mean(),
                (high - low).max(),
            ]
        )

    clean = {}
    for tag in ["mean", "donor", "zero", "erase", "opposite"]:
        m = rows[tag]
        x = m["gain"]
        clean[tag] = dict(
            type=detail(types(x)),
            host=x.mean(),
            ordinary=types(x)[~exc[p["reps"]]].mean(),
            fold=foldmeans(G[p["types"]] @ x),
            hist=hist(x),
            special=x[exc].mean(),
            repeat=repeat(x),
            kl=av(m["kl"]),
            rank=av(m["rank"]),
            shift=dist(types(m["excursion"])),
            large=(types(m["excursion"]).abs() > 3).sum(),
            survivors=dist(types(m["outE"])),
            change=av(m["flip"]),
            rankCost=av(m["rankGain"]),
        )
    swaps = {}
    for tag in ["near", "random"]:
        size = p["a"][p[tag]] - p["a"]
        ori = t.where(size < 0, -1.0, 1.0).double()
        for origin, fg in [("", "10"), ("R", "R10"), ("S", "10"), ("T", "R10")]:
            m, n, o = [rows[tag + v] for v in [fg, origin + "01", origin + "11"]]
            orient = -ori if origin in ("R", "T") else ori
            row = {}
            for field in ["z", "outE", "cost", "gain"]:
                u, v, w = [a[field] for a in [m, n, o]]
                terms = t.stack([u, w - v, v, w - u, w - u - v, w], 1)
                if field in ("z", "outE"):
                    terms = terms * orient[:, None]
                row[field] = av(terms)
                if field == "z":
                    row.update(
                        pool=t.stack(
                            [pool(types(size.abs()), types(y)) for y in terms.T]
                        ),
                        absInteraction=detail(types((w - u - v).abs())),
                        interaction=detail(types(terms[:, 4])),
                        flips=(
                            (u * (w - v) < 0)
                            & first
                            & (u.abs() > m["eps"])
                            & ((w - v).abs() > o["eps"] + n["eps"])
                        ).sum(),
                        exceptional=terms[exc].mean(0),
                        ties=(size[first] == 0).sum(),
                        distinct=len(p[tag][first].unique()),
                    )
            row["rescue"] = detail(types(o["gain"]))
            swaps[tag + origin] = row
    transfers = {}
    for tag in ["jn", "jr"]:
        for q in [8, 2, 1]:
            trans_a, trans_b, trans_c = [rows[tag + n + str(q)] for n in "FBJ"]
            inc = trans_c["dose"]
            interaction = trans_c["z"] - trans_a["z"] - trans_b["z"]
            key = p["i"] * 128 + p[tag]
            used = t.unique(key[first])
            mask = (used[:, None] == key) & first
            weights = mask.double() / mask.sum(1, True)
            spread = trans_c["z"].masked_fill(~mask, -t.inf).amax(1) - trans_c[
                "z"
            ].masked_fill(~mask, t.inf).amin(1)
            response = weights @ trans_c["z"]
            mixed = (mask & (trans_c["z"] > trans_c["eps"])).any(1) & (
                mask & (trans_c["z"] < -trans_c["eps"])
            ).any(1)
            transfers[tag + str(q)] = dict(
                focal=[pooled(inc, m["z"]) for m in (trans_a, trans_b, trans_c)],
                whole=pooled(inc, trans_c["outE"]),
                contrast=contrast(tag + "J" + str(q)),
                raw=detail(types(trans_c["z"])),
                nonadditive=detail(types(interaction)),
                pairs=len(used),
                mixed=mixed.sum(),
                spread=dist(spread),
                equalPairs=pool(weights @ inc, response),
                pairTies=((weights @ inc) == 0).sum(),
                fold=t.stack(
                    [
                        pool(
                            inc[first & (fold == f)], trans_c["z"][first & (fold == f)]
                        )
                        for f in range(5)
                    ]
                ),
                nearest=dist(types(trans_c["nnRatio"])),
                bad=((trans_c["z"] > trans_c["eps"]) & first).sum(),
                trio=av(trans_c["energyE"]),
                gainF=detail(types(trans_a["gain"])),
                gainB=detail(types(trans_b["gain"])),
            )
    report = dict(
        W=k,
        swaps=swaps,
        transfers=transfers,
        clean=clean,
        leverage=p["leverage"],
        schedule=p["schedule"],
        controls={
            tag: contrast(tag) for tag in ["reflect", "gateTurn", "shrink", "inflate"]
        },
        roots=[dist(types(x)) for x in roots.T],
        fixed=-t.stack([a.mean(), 1 + a.mean()]) / b.mean(),
        small=switches(128),
        large=switches(2),
        determinant=dist(types(1 + a + p["B"])),
        slope=[pool(center(p["a"][m]), center(p["z"][m])) for m in ms + [normal]],
        parity=p["parity"],
        axes=av(
            t.stack(
                [a, b, p["B"], dot(p["grad"], p["v"]), p["v"] @ p["f"], norm(p["v"])], 1
            )
        ),
    )
    publish("tests" + str(k), dict(roots=roots), report)


def main():
    for k in req["anchors"]:
        if "parentextra" + str(k) in inputs:
            analyze(k)
