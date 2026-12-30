"""A0 only. No clean block access."""


def run_qualify():
    syn = qualification.qualify(dev)
    hosts, _ = original_panel()
    assert hosts[:, 0].unique().numel() == 97
    assert mask.sum() == 23521
    scores = []
    for k in (0, 2880, 2881, 14400, 29052):
        if k not in visible:
            continue
        get, p, info = checked(k, fetch(k))
        assert (info is not None) == (k > 0 and k - 1 in visible)
        assert t.cat(p).shape == (240, M)
        if "snap" + str(k) not in inputs:
            continue
        m = matrices(k)
        paths = vectors(m)
        assert paths.shape == (3, M, 384) and paths.isfinite().all()
        dot = paired(*paths[2, focal].double())
        if k == 0:
            assert abs(dot - 0.019) < 0.0006
        if k == 29052:
            assert abs(dot + 0.9712343) < 0.0000001
        if len(m) == 297 and k - 1 in visible:
            for key, field in [("moment1", "m1"), ("moment2", "m2")]:
                assert t.allclose(
                    get(key).view(3, U)[:, ids],
                    vectors(m, field).double().norm(dim=-1).float(),
                    rtol=2e-6,
                    atol=1e-30,
                )
        scores.append(t.stack([T(k), dot, T(len(m))]))
    z = t.stack(scores)
    assert len(z) >= 4
    publish(
        "qualification",
        dict(**syn, specimens=z, mask=mask, day=days),
        dict(
            specimens=z,
            sites=240,
            addresses=len(ids),
            states=len(vis),
            updates=len(timescope(1)),
            tokens=hosts[:, 0].unique().numel(),
            seam=2881 in visible,
        ),
    )


def multiskill(inputs, y, groups):
    # Shared slopes and a per-coordinate intercept, same held family for all features.
    x = t.stack(inputs, -1)
    keep = (groups[:, None] != groups[None]).double()
    keep /= keep.sum(1, True)
    xm = t.einsum("ij,jck->ick", keep, x)
    ym = keep @ y
    gram = t.einsum("ij,jck,jcl->ikl", keep, x, x) - xm.mT @ xm
    rhs = keep @ (x * y[:, :, None]).sum(1) - (xm * ym[:, :, None]).sum(1)
    beta = t.linalg.pinv(gram, rtol=1e-12, hermitian=True) @ rhs[:, :, None]
    pred = ((x - xm) @ beta).squeeze(-1)
    return 1 - div((y - ym - pred).square().sum(), (y - ym).square().sum())


def run_host():
    hosts, _ = original_panel()
    tokens = hosts[:, 0]
    store = {}

    def deliver(name, row, summary):
        assert (
            row["p0_line"][:, 9].max() < 1e-8
            and row["p0_line"][:, 10].abs().max() < 1e-10
        )
        assert row["p0_line"][:, 5].min() > -1e-6
        store.update(row)
        summary.update(pos1=row["p1_line"], coeff=row["p0_variationShare"])
        publish(name, row, summary)

    cache = {k: loadpart("host" + str(k)) for k in ds.HOST_DAYS}
    ds.host_study(lambda n: cache[int(n[4:])], deliver, tokens)
    directions = t.stack(
        [
            op.unit(
                op.cent(v["last"][:, 0, 1].double())[
                    op.cent(v["last"][:, 0, 1].double()).norm(dim=1).argmax()
                ]
            )
            for v in cache.values()
        ]
    )
    rows = []
    for k, v in cache.items():
        b, u, f, out5 = v["first"][:, 0].double().unbind(1)
        x, z, ff, post = v["last"][:, 0].double().unbind(1)
        cx, cy = op.cent(x), op.cent(z)
        duplicate = t.where(
            tokens[:, None] == tokens[None],
            t.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist"),
            0,
        ).max()
        remainder = ff - z
        zz = op.cent(remainder)
        rows.append(
            dict(
                day=T(k, I),
                pool=t.stack(
                    [
                        ds.held_skill(out5 - u, x, tokens),
                        ds.held_skill(out5, x, tokens),
                        multiskill([out5 - u, u], x, tokens),
                        multiskill([b, f - u], x, tokens),
                        multiskill([b, f - u, u], x, tokens),
                    ]
                ),
                frozen=(cx @ directions.T).square().sum(0) / cx.square().sum(),
                duplicate=duplicate,
                excess=t.stack([2 * ((cx + cy) * zz).sum(), zz.square().sum()])
                / cx.square().sum(),
                meanCos=paired(u.mean(0), z.mean(0)),
                variationCos=paired(op.cent(u), cy),
                worse=((cx + cy).norm(dim=1) > cx.norm(dim=1)).sum(),
                pos1whole=div(
                    op.cent(v["last"][:, 1, 3].double()).square().sum(),
                    op.cent(v["last"][:, 1, 0].double()).square().sum(),
                ),
            )
        )
    z = stackmap(rows)
    publish(
        "ablationfree",
        z,
        dict(
            **z,
            closure=store["p0_line"][:, 10].abs().max(),
            rank_error=store["p0_line"][:, 9].max(),
        ),
    )


def run_grid():
    packets = {"h" + str(k): loadpart("h" + str(k)) for k in range(0, N, 480)}
    j = t.cat([v["joint"] for v in packets.values() if "joint" in v])
    want = T(sorted(map(int, req["counts"])), I)
    assert t.equal(days[j[:, -1].bool()], want)
    assert t.equal(
        j[j[:, -1].bool(), 6], T([req["counts"][str(i)] for i in want.tolist()], I)
    )
    full = T(req["restarts"], I)

    def deliver(name, row, summary):
        if name == "clocks":
            _, summary = calendar(
                days,
                j[:, [0, 1, 2, 6]] > 64,
                t.isin(days, full),
            )
            for label, sel in [
                ("historical", j[:, -1].bool()),
                ("moments", row["support"]),
            ]:
                _, info = calendar(
                    days[sel],
                    j[sel][:, [0, 1, 2, 6]] > 64,
                    t.ones_like(days[sel], dtype=t.bool),
                )
                summary[label] = info["observed"]
            summary.update(
                terminal=j[-1],
                publicDates=row["publicDays"],
                restarts=len(full),
                historicalParity=len(want),
            )
            row["restartMap"] = full
        if name == "allaxes":
            take = ~t.isin(ar(384), axes)
            z = row["maximum"].masked_fill(~take, -1)
            winner = z.flatten().argmax()
            summary.update(
                nontrio=t.stack(
                    [
                        winner // 384,
                        winner % 384,
                        z.flatten()[winner],
                        row["dateOfMaximum"].flatten()[winner],
                    ]
                )
            )
            if req["cap"] == 200000000:
                for field in ["features", "midrank"]:
                    row.pop(field)
        publish(name, row, summary)

    ds.grid_study(packets.__getitem__, deliver, ok, days, full)
