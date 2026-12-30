"""CUDA worker preamble after verified decoder initialization."""

op = measures
ds = studies
assert list(ds.HOST_DAYS) == req["anchors"]
assert mask[8999] and mask[24407] and mask[11072] and mask[13019]
assert t.equal(ids, t.where(eligible.flatten())[0])
focal = t.searchsorted(ids, T([8999, 24407], I))
axes = T([315, 343, 270], I)
trio = t.isin(ar(384), axes)
days = T(
    [k for k, v in enumerate(doc("provenance")) if v is not None and v[3] is not None],
    I,
)
assert len(days) == 1248 and ok[days].all()
gaps = (~ok).long().cumsum(0)
sealed = []
charged = 0


def reserve(name, size):
    global charged
    charged += size + 200000
    assert charged < req["quota"] and name not in sealed
    assert not (Path.cwd() / "stop").exists()
    sealed.append(name)


def paired(x, y):
    return div((x * y).sum(), x.norm() * y.norm())


def calendar(s, h, restart):
    clocks = op.schedules(s, h, restart, ok)
    short = {}
    for name in ("observed", "public", "restart"):
        d = clocks[name + "Days"]
        z = clocks[name + "Visits"]
        if not len(d):
            continue
        first = clocks[name + "First"]
        left = t.searchsorted(d, first)
        preceding = d[(left - 1).clamp_min(0)]
        bounds = t.stack(
            [
                t.where(
                    (left > 0) & (gaps[preceding] == gaps[first.clamp_min(0)]),
                    preceding,
                    -1,
                ),
                first,
            ],
            1,
        )
        short[name] = dict(
            n=len(d),
            bounds=bounds,
            entries=clocks[name + "Entry"],
            exits=clocks[name + "Exit"],
            positive=z.sum(0),
            unbroken=clocks[name + "Unbroken"].sum(),
        )
        clocks[name + "Brackets"] = bounds
    return clocks, short
