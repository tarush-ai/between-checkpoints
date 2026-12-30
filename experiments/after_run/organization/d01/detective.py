"""D01 adaptive analysis. Read sealed CUDA packets only. No model or panel."""


def examine(k):
    p = loadpart("base" + str(k))
    matched = loadpart("matched" + str(k))
    m = unpack(matched)
    r = unpack(loadpart("core" + str(k)))
    r.update(unpack(loadpart("extra" + str(k))))
    G = p["groups"]
    first = p["first"]
    exc = p["exception"]
    fold = p["fold"]
    x, a, g, e = p["x"], p["a"], p["grad"], p["e"]

    def types(v):
        return combine(G, v)

    def slopes(d, n, key):
        return (d[n + "2p"][key] - d[n + "2m"][key]) / p["sd"]

    def even(d, n, key="gain"):
        return (d[n + "2p"][key] + d[n + "2m"][key]) / 2

    def cross(a, b):
        return ((a[:, None] > 0).long() * 2 + (b[:, None] > 0).long() == ar(4)).sum(0)

    def repeat(y):
        low = y.masked_fill(~(G > 0), t.inf).amin(1)
        high = y.masked_fill(~(G > 0), -t.inf).amax(1)
        return ((low < -1e-4) & (high > 1e-4)).sum()

    def compare(d, left, y, right):
        before = types(even(d, left))
        after = types(even(y, right))
        shift = after - before
        u = slopes(y, right, "z") - slopes(d, left, "z")
        err = (
            slopes(y, right, "outE")
            - slopes(d, left, "outE")
            - slopes(y, right, "da")
            + slopes(d, left, "da")
            - u
        )

        def block(v, n):
            return t.stack(
                [
                    types(even(v, n, z)).mean()
                    for z in [
                        "cost",
                        "gain",
                        "kl",
                        "clampkl",
                        "klGain",
                        "rankGain",
                        "rest",
                        "flip",
                        "norm",
                        "nnRatio",
                    ]
                ]
            )

        def resolution(v, n):
            return t.stack([v[n + tag]["eps"].max() for tag in ["2p", "2m"]])

        return dict(
            sign=cross(before, after),
            change=detail(shift),
            before=block(d, left),
            after=block(y, right),
            slope=detail(types(u)),
            otherMax=err.abs().max(),
            readErrors=t.stack([resolution(d, left), resolution(y, right)]),
            withoutExtreme=detail(shift[~exc[p["reps"]]]),
            folds=t.stack([shift[p["fold"][p["reps"]] == i].mean() for i in range(5)]),
            repeat=t.stack([repeat(even(d, left)), repeat(even(y, right))]),
        )

    radius = {
        a: compare(r, a, m, b)
        for a, b in [("cancel", "plus"), ("neg", "minus"), ("joint", "trimmed")]
    }
    comparison = compare(r, "e", r, "joint")
    joint = types(even(r, "joint"))
    allthree = (
        (types(even(r, "e")) < 0) & (types(even(r, "v")) < 0) & (joint > 0)
    ).sum()
    # Evaluate the local slope after random deletion with matched numbers of removed training types.
    # Scalar projected covariance is enough, without rerunning the neuron.
    random = rng(7003)
    nulls = []
    number = 7 if k == 22320 else 1
    byfold = []
    for i in range(5):
        train = first & (fold != i)
        test = first & (fold == i)
        vals = a[train]
        fgrad = g[test].mean(0)
        z = x[train] @ fgrad
        order = t.rand((1024, len(z)), generator=random, device=dev, dtype=F).argsort(1)
        valid = order[:, number:]
        xx = vals[valid]
        yy = z[valid]
        xx = xx - xx.mean(1, True)
        nulls.append(dot(xx, yy) / dot(xx, xx) * test.double().sum())
        byfold.append(
            t.stack(
                [
                    p["sd"][test].mean(),
                    dot(g[test], e + p["v"][test]).mean(),
                    dot(g[test], e + matched["adapt"][test]).mean(),
                    matched["affected"][test].double().mean(),
                ]
            )
        )
    draws = t.stack(nulls).sum(0) / 97
    planned = dot(g, e + matched["adapt"])
    actual = slopes(m, "trimmed", "z")
    old = slopes(r, "joint", "z")
    exposed = first & matched["affected"]

    def block(mask):
        if not mask.any():
            return None
        return dict(
            n=mask.sum(),
            old=old[mask].mean(),
            new=actual[mask].mean(),
            difference=detail((actual - old)[mask]),
        )

    cal = dict(
        byfold=t.stack(byfold),
        old=dot(g, e + p["v"])[first].mean(),
        new=planned[first].mean(),
        null=dist(draws),
        smaller=(draws <= planned[first].mean()).sum(),
        exposed=block(exposed),
        unexposed=block(first & ~exposed),
        near=dist(types(even(m, "trimmed", "nnRatio"))),
    )
    # Fixed earlier A+B challenge type. Compare its actual factors with the other starts.
    u, b, s = p["factors"][:, 0].double().T
    col = t.stack(
        [
            u,
            b,
            s,
            p["a"],
            p["z"],
            p["A"],
            p["B"],
            norm(g),
            (x @ p["e"] + p["z"]),
            norm(x),
            p["y"].double() @ e,
            old,
            actual,
            r["zero"]["gain"],
            r["mean"]["gain"],
            r["donor"]["gain"],
            r["erase"]["gain"],
        ],
        1,
    )
    unusual = dict(
        summary=t.stack([col[exc].mean(0), col[first & ~exc].median(0).values]),
        fold=fold[exc].min(),
        muted=((s.abs() < 0.01 * s[first].abs().median()) & first).sum(),
        missed=(((1 + p["A"] + p["B"] / p["ratio"]) > 0) & first).sum(),
    )
    # Local determinant, resolved finite projection along near-writer and fixed perturbations.
    det = 1 + p["A"] + p["B"]
    angle = p["ratio"]
    q = slopes(r, "parallel", "z")
    # Input is e + .410 f. Project the resulting residual onto the current full writer.
    along = (slopes(r, "parallel", "da") + angle * slopes(r, "parallel", "df")) / (
        1 + angle.square()
    )
    net = (slopes(r, "parallel", "outE") + angle * slopes(r, "parallel", "outF")) / (
        1 + angle.square()
    )
    weight = norm(center(x[:, trio])).square()
    top = norm(center(x[first][:, trio])).argsort(descending=True)[:7]
    member = t.zeros_like(first)
    member[t.where(first)[0][top]] = True
    negative = det < 0
    orientation = dict(
        negative=(first & negative).sum(),
        top=(member & negative).sum(),
        share=weight[negative].sum() / weight.sum(),
        finiteNegative=((along + q < 0) & first).sum(),
        terminalNegative=((net < 0) & first).sum(),
        common=((net < 0) & (along + q < 0) & negative & first).sum(),
        k=angle,
        worst=det[first].min(),
        ordinary=det[first & ~member].min(),
        whole=dist(net[first]),
        focal=dist((along + q)[first]),
        gate=dist(b[first & negative]),
        restGate=dist(b[first & ~negative]),
    )
    # Quantify when an off-type direction has the wrong sign and when it changes with the recipient.
    transfer = {}
    for tag in ["jn", "jr"]:
        pairs = p["i"] * 128 + p[tag]
        unique = t.unique(pairs[first])
        mask = (pairs == unique[:, None]) & first
        mix = mask.double() / mask.sum(1, True)
        fromOutlier = exc[p["i"]] | exc[p[tag]]
        for level in ["8", "2", "1"]:
            v = r[tag + "J" + level]
            u0 = r[tag + "F" + level]
            b0 = r[tag + "B" + level]
            da = v["dose"]
            z = v["z"]
            mean = mix @ z
            amp = mix @ da
            parts = mask & (z > v["eps"])
            denom = (z[first] - z[first].mean()).square().sum()
            clusters = t.randint(
                len(unique), (2048, len(unique)), device=dev, generator=rng(770)
            )
            slope = div((mean * amp)[clusters].sum(1), amp.square()[clusters].sum(1))
            clusterGain = mix @ (G[p["types"]] @ v["gain"])
            ok = first & ~fromOutlier & ~exc
            transfer[tag + level] = dict(
                between=(mask.sum(1) * (mean - z[first].mean()).square()).sum() / denom,
                pairSigns=(mean > 0).sum(),
                positives=parts.sum(),
                n=len(unique),
                pairCI=interval(slope),
                pairGain=detail(clusterGain),
                noExceptional=pool(da[ok], z[ok]),
                exposed=fromOutlier[first].sum(),
                wrongSize=dist(da[parts.any(0)]),
                rightSize=dist(da[first & (z < -v["eps"])]),
                nonadditivity=detail(types(z - u0["z"] - b0["z"])),
                power=t.stack(
                    [
                        av
                        for av in [
                            types(da.square() * (z > 0)).mean()
                            / types(da.square()).mean(),
                            types(da.square()).max() / types(da.square()).sum(),
                        ]
                    ]
                ),
            )
    # Separate sign-specific power from arbitrary deviation around a favorable point.
    v = types(r["erase"]["gain"])
    w = types(r["opposite"]["gain"])
    meanCost = types(r["mean"]["gain"])
    clean = dict(
        even=detail((v + w) / 2),
        diff=detail(v - w),
        cross=cross(v, w),
        repeat=repeat(r["erase"]["gain"]),
        meanTrim=detail(meanCost[meanCost.abs().argsort()[:-5]]),
        meanRepeat=repeat(r["mean"]["gain"]),
        zeroCount=(types(r["zero"]["gain"]) > 0).sum(),
        zeroMeanCross=cross(types(r["zero"]["gain"]), meanCost),
    )
    levels = {}
    for name in ["e", "v", "joint", "cancel", "neg", "f", "flat"]:
        values = []
        for n in ["128", "32", "8", "2"]:
            if name + n + "p" not in r:
                continue
            l, h = [r[name + n + s] for s in "mp"]
            even0 = types((h["gain"] + l["gain"]) / 2)
            eps = types((h["eps"] + l["eps"]) / (h["dose"] - l["dose"]))
            finite = types((h["z"] - l["z"]) / (h["dose"] - l["dose"]))
            values.append(
                t.stack(
                    [
                        even0.mean(),
                        even0.median(),
                        (even0 > 0).sum(),
                        eps.max(),
                        (finite.abs() <= eps).sum(),
                        (finite.abs() < eps * 10).sum(),
                        (finite < -eps).sum(),
                        (finite > eps).sum(),
                    ]
                )
            )
        levels[name] = t.stack(values)
    publish(
        "detail" + str(k),
        dict(negative=negative, top=member, random=draws, matched=actual),
        dict(
            W=k,
            radius=radius,
            common=allthree,
            comparison=comparison,
            cal=cal,
            unusual=unusual,
            orientation=orientation,
            transfer=transfer,
            clean=clean,
            levels=levels,
        ),
    )
    return dict(
        W=T(k, I),
        members=member,
        negative=negative,
        cost=meanCost,
        joint=joint,
        types=p["types"],
        old=types(old),
        adjusted=types(actual),
        silent=s,
    )


def main():
    days = sorted([k for k in req["anchors"] if "parentmatched" + str(k) in inputs])
    rows = [examine(k) for k in days]
    table = stackmap(rows)
    assert (table["types"] == rows[0]["types"]).all()

    def pairwise(x):
        return nn.normalize(x - x.mean(1, True)) @ nn.normalize(x - x.mean(1, True)).T

    publish(
        "across",
        table,
        dict(
            days=days,
            cost=pairwise(table["cost"]),
            joint=pairwise(table["joint"]),
            adjusted=pairwise(table["adjusted"]),
            alwaysPositive=(table["cost"] > 0).all(0).sum(),
            alwaysNegative=(table["cost"] < 0).all(0).sum(),
            jointPositive=(table["joint"] > 0).all(0).sum(),
        ),
    )
