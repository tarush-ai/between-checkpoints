"""Adaptive D01 continuation. One baseline plus six edited inputs and six clamps. No full calls."""


def followup():
    hosts, block = original_panel()
    assert req["mode"] == "extend" and req["matched"]
    for k, _ in req["segments"]:
        assert req["used"][str(k)] == (243 if k in (29052, 19620) else 242)
        old = unpack(loadpart("core" + str(k)))
        old.update(unpack(loadpart("extra" + str(k))))
        tr = Trial(k, hosts, block)
        p = tr.p
        x, e, f = p["x"], p["e"], p["f"]
        G = p["groups"]
        first = p["first"]
        sd = p["sd"]
        a = p["a"]
        fold = p["fold"]
        # No access to scores, donors or held outcomes when training.
        v = t.empty_like(x)
        affected = t.zeros_like(first)
        cut = 7 if k == 22320 else 1
        for i in range(5):
            train = t.where(first & (fold != i))[0]
            score = norm(center(x[train][:, trio]))
            order = train[score.argsort(descending=True)]
            affected = affected | ((fold == i) & p["exception"][order[:cut]].any())
            b = order[cut:]
            u = center(a[b])
            learned = u @ center(x[b] - scale(e, a[b])) / u.square().sum()
            v = t.where((fold == i)[:, None], learned[None, :], v)
        stats = {}
        for tag, base, d in [
            ("trimmed", "joint", e + v),
            ("plus", "cancel", e + 0.656 * f),
            ("minus", "neg", e - 0.656 * f),
        ]:
            for sign in [-1, 1]:
                dose = sign * sd / 2
                h = x + scale(d, dose)
                if tag != "trimmed":
                    # Identical direction of edited input, matched to recipient's original RMS.
                    h = scale(unit(h), norm(x))
                    close(radius(h), radius(x))
                tr.arm(label(tag, 2, sign), h, dose)
            r = [tr.rows[label(tag, 2, i)] for i in [1, -1]]
            b0 = [old[label(base, 2, i)] for i in [1, -1]]

            def slope(rows, key):
                return (rows[0][key] - rows[1][key]) / sd

            def gain(rows, key="gain"):
                return combine(G, (rows[0][key] + rows[1][key]) / 2)

            def foldavg(y):
                return t.stack([y[first & (fold == i)].mean() for i in range(5)])

            z = slope(r, "z")
            pre = slope(b0, "z")
            change = gain(r) - gain(b0)
            special = p["exception"]
            dr = t.stack([q["dr"] for q in r]).abs().max()
            stats[tag] = dict(
                old=pre[first].mean(),
                new=detail(z[first]),
                change=detail((z - pre)[first]),
                gain=detail(gain(r)),
                gainChange=detail(change),
                oldGain=gain(b0).mean(),
                kl=gain(r, "klGain").mean(),
                free=gain(r, "cost").mean(),
                fold=foldavg(z),
                affected=(affected & first).sum(),
                special=z[special].mean(),
                ordinary=z[first & ~special].mean(),
                dr=dr,
                step=slope(r, "da")[first].mean(),
                focal=slope(r, "focusE")[first].mean(),
                out=slope(r, "outE")[first].mean(),
                other=slope(r, "outF")[first].mean(),
                gap=(z - pre).abs().max(),
                angle=dot(unit(x + scale(d, sd / 2)), unit(x)).mean(),
            )
        assert tr.counts["suffix"] == req["used"][str(k)] + 13
        publish(
            "matched" + str(k),
            dict(
                adapt=v,
                affected=affected,
                **{
                    tag + "__" + key: val
                    for tag, row in tr.rows.items()
                    for key, val in row.items()
                },
            ),
            dict(
                W=k,
                cut=cut,
                stats=stats,
                counts=tr.counts.copy(),
                error=t.stack(tr.bounds).amax(0),
            ),
        )
        del tr
