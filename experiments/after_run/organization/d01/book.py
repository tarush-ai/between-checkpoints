"""Held-type and host estimates by signed arm, plus independent checks of paired algebra."""


def main():
    for k in sorted(req["anchors"]):
        if "parentmatched" + str(k) not in inputs:
            continue
        p = loadpart("base" + str(k))
        r = {}
        for stem in ["core", "extra", "matched"]:
            d = unpack(loadpart(stem + str(k)))
            assert not set(d) & set(r)
            r.update(d)
        G = p["groups"]
        loss = r["mean"]["loss"] - r["mean"]["gain"]
        for tag in ("near", "random"):
            own = p[tag]
            for cell, rev in [("01", "10"), ("10", "01"), (None, "11")]:
                for n in ["z", "outE", "outF", "da", "df"]:
                    b = r[tag + cell][n] if cell else t.zeros_like(loss)
                    close(b - r[tag + "11"][n], r[tag + "R" + rev][n], eps=1e-8)
            close(
                r[tag + "R11"]["loss"] - r[tag + "R11"]["cost"],
                G[p["types"][own]] @ loss,
            )
        fields = sorted(set().union(*(a.keys() for a in r.values())))
        names = sorted(r)
        error = []
        for name in names:
            v = r[name]
            if "clampkl" in v:
                close(v["clampkl"] - v["kl"], v["klGain"])
                close(v["clamploss"] - v["loss"], v["gain"])
                close(v["z"] + v["da"], v["focusE"])
                close(v["z"] * p["ratio"] + v["df"], v["focusF"])
                assert ((v["truth"] - v["z"]).abs() <= v["eps"] + 1e-9).all()
                error.append(
                    t.stack(
                        [
                            (v["outE"] - v["clampE"] - v["z"]).abs().max(),
                            (v["outF"] - v["clampF"] - p["ratio"] * v["z"]).abs().max(),
                        ]
                    )
                )
            if not name.startswith(("nearR", "nearT", "randomR", "randomT")):
                close(v["loss"] - v["cost"], loss)
        values = t.stack(
            [
                t.stack([r[n].get(key, t.full_like(loss, t.nan)) for key in fields], 1)
                for n in names
            ]
        )
        host = values.mean(1)
        typeLevel = G @ values
        balanced = typeLevel.mean(1)
        gains = typeLevel[:, :, fields.index("gain")]
        boot = t.quantile(gains[:, samples(97)].mean(2), T([0.025, 0.975]), dim=1).T
        q = t.quantile(gains, T([0, 0.05, 0.5, 0.95, 1]), dim=1).T
        stat = t.cat([boot, q, (gains > 0).sum(1, True)], dim=1)
        assert t.isfinite(stat).all() and t.stack(error).max() < 0.01
        for i in range(0, len(names), 44):
            s = slice(i, i + 44)
            publish(
                "book" + str(k) + "p" + str(i),
                dict(host=host[s], equal=balanced[s], stat=stat[s]),
                dict(
                    W=k,
                    n=len(names),
                    error=t.stack(error).amax(0),
                    names=names[s],
                    fields=fields,
                    host=host[s],
                    equal=balanced[s],
                    stat=stat[s],
                    cleanHost=loss.mean(),
                    cleanType=(G @ loss).mean(),
                ),
            )
