"""A1. Continuous single weight stream. No clean calls or native rescan."""

rank_dates = [
    0,
    1000,
    2000,
    2400,
    2800,
    2880,
    3100,
    4040,
    5000,
    7460,
    9600,
    14400,
    20000,
    24840,
    28800,
    29052,
]
def targets():
    global rival, seven
    rival = t.searchsorted(ids, T([11072, 13019], I))
    seven = T([315, 343, 270, 65, 332, 131, 248], I)

if "ids" in globals():
    targets()


def census(k, w, early_mask):
    q = op.unit(w.double())
    residual = (
        w.double() - t.stack([w[idx].double().mean(0) for idx in members])[blocks]
    )
    load = q[:, axes].square().sum(1)
    unitnorm = w.double().norm(dim=1)
    info = dict(
        day=T(k, I),
        physical=ids,
        loading=load.float(),
        writerNorm=unitnorm.float(),
        mask=early_mask,
        signedChannels=w[:, seven],
        rival=paired(*w[rival].double()),
    )
    summary = dict(day=k)
    for label, matrix in [
        ("raw", w),
        ("other", w[:, ~trio]),
        ("center", residual[:, ~trio]),
        ("blind", w[:, early_mask]),
    ]:
        a = op.unit(matrix.double())
        target = (a[focal[0]] * a[focal[1]]).sum()
        pool = []
        counts = []
        low = []
        best = []
        for ix, sel in enumerate(members[:-1]):
            rest = t.where(blocks > ix)[0]
            dot = a[sel] @ a[rest].T
            assert dot.isfinite().all()
            amp = dot.abs()
            signed = t.stack(
                [
                    t.stack(
                        [
                            ((sign * dot) >= r).sum()
                            for r in (0.50, 0.65, 0.75, 0.8, 0.9)
                        ]
                    )
                    for sign in (-1, 1)
                ]
            )
            stats = t.stack(
                [
                    T(dot.numel(), I),
                    (amp > target.abs() + 1e-11).sum(),
                    ((amp - target.abs()).abs() <= 1e-11).sum(),
                    *signed.flatten(),
                ]
            )
            counts.append(stats)
            i, j = t.where(amp >= 0.8)
            pool.append(t.stack([ids[sel[i]], ids[rest[j]], dot[i, j]], 1))
            # Simple random sample without replacement, conditional on the layer and lower tail.
            flat = amp.flatten()
            size = (flat < 0.8).sum()
            sample = t.randint(len(flat), (256,), device=dev, generator=g).unique()
            # Independent random keys prevent lexicographic truncation.
            sample = sample[flat[sample] < 0.8]
            sample = sample[t.randperm(len(sample), device=dev, generator=g)[:96]]
            i = sample // len(rest)
            j = sample % len(rest)
            low.append(
                t.stack(
                    [
                        ids[sel[i]],
                        ids[rest[j]],
                        dot[i, j],
                        (len(sample) / size.double()).expand_as(i),
                    ],
                    1,
                )
            )
            disjoint = (~t.isin(sel, focal))[:, None] & (~t.isin(rest, focal))[None]
            win = amp.masked_fill(~disjoint, -1).argmax()
            i, j = win // len(rest), win % len(rest)
            best.append(t.stack([ids[sel[i]], ids[rest[j]], dot[i, j]]))
        c = t.stack(counts)
        total = c.sum(0)
        assert total[0] == 259330050 and total[2] >= 1
        tail = t.cat(pool)
        assert len(tail) == total[6] + total[11]
        top = t.stack(best)
        top = top[top[:, 2].abs().argmax()]
        report = t.stack([target, total[1] + 1, total[2], total[6], total[11], *top])
        if label == "raw":
            if k == 0:
                assert total[1] + 1 == 184481357
            if k == 7460:
                assert total[1] + 1 == 40304
            if k >= 9600:
                assert total[1] == 0
        if label == "other" and k == 29052:
            assert total[1] + 1 == 149
        if label == "center" and k == 29052:
            assert total[1] + 1 == 157
        info[label + "Stats"] = c
        info[label + "Tail"] = tail
        info[label + "Sample"] = t.cat(low)
        info[label + "Ranking"] = report
        summary[label] = report
    publish("rank" + str(k), info, summary)


def rates(k, m, a, v):
    # Within-block even and odd physical ID folds choose the other fold's set.
    fold = blocks * 2 + ids % 2
    size = t.bincount(fold, minlength=32)
    out = (
        t.zeros((3, 32, 384), device=dev, dtype=F).index_add_(
            1, fold, div(v, v.sum(-1, True))
        )
        / size[:, None]
    )
    nominated = out.topk(4, dim=-1).indices
    chosen = t.zeros_like(out, dtype=t.bool).scatter_(2, nominated, True)[:, fold ^ 1]
    ref = t.isin(ar(384), seven[:4])[None, None, :]
    # Match nominated control axes on ordinary normalized input exposure when paired.
    packet = []
    for sel, values in [
        (chosen, v),
        (trio[None, None, :], v),
        (ref, v),
        (chosen.roll(113, -1), v),
        (chosen, v[:, :, t.randperm(384, device=dev, generator=g)]),
    ]:
        z = op.discount(a, values, k, sel)
        error = z[..., 4].abs() / (1 + z[..., 2].abs())
        assert (error.nan_to_num() < 1e-9).all()
        med = t.nanmedian(
            nn.pad(z[:, :, :3], (0, 0, 0, 1), value=t.nan)[:, pad], dim=2
        ).values
        packet.append(
            dict(
                median=med.float(),
                undefined=(~z.isfinite()).sum(1),
                personal=z[:, focal],
                maximum=error.nan_to_num().max(),
            )
        )
    return dict(
        **stackmap(packet),
        axes=nominated.int(),
        day=T(k, I),
        moment=a[:, focal].float(),
        second=v[:, focal].float(),
    )


def run_weights():
    assert req["segments"][0][0] == 0
    clockpack = loadpart("clocks")
    assert t.equal(clockpack["day"], days)
    assert t.equal(T(req["restarts"], I), clockpack["restartMap"])
    prev = initial = last = None
    rows = []
    snapshots = []
    frozen = ~trio
    pilots = []
    for lo, hi in req["segments"]:
        band = []
        for k in range(lo, hi):
            if "snap" + str(k) not in inputs:
                continue
            m = matrices(k)
            paths = vectors(m)
            x = paths[:, focal].clone()
            if initial is None:
                initial = x.clone()
            adjacent = last is not None and gaps[k] == gaps[last]
            r = ds.geometry_day(paths, ids, initial, prev if adjacent else None)
            q = op.unit(paths[2].double())
            u = q[focal]
            if k == 2880:
                q0 = u.prod(0).abs().masked_fill(trio, -1)
                frozen = ~trio & ~t.isin(ar(384), q0.topk(16).indices)
            if k in rank_dates:
                census(k, paths[2], frozen)
            if len(m) == 297 and k - 1 in visible:
                a = vectors(m, "m1").double()
                v = vectors(m, "m2").double()
                snapshots.append(rates(k, m, a, v))
            b5, b15 = members[5], members[15]
            pair = q[b5] @ q[b15].T
            strength = r["dotPair"][2].abs()
            r.update(
                day=T(k, I),
                rival=paired(*q[rival]),
                pairRank=(pair.abs() > strength + 1e-11).sum() + 1,
                target=u[:, seven],
                trimmed=paired(*u[:, ~trio]),
                early=paired(*u[:, frozen]),
                fixed=paired(*u[:, ~t.isin(ar(384), seven)]),
                stepNorm=(x - prev).double().norm(dim=2)
                if adjacent
                else t.full((3, 2), t.nan, device=dev, dtype=F),
            )
            band.append(r)
            rows.append(r)
            prev, last = x, k
        if band:
            z = stackmap(band)
            assert z["turn"][:, :, -1].nan_to_num().abs().max() < 1e-10
            publish(
                "weights" + str(lo),
                z,
                dict(
                    first=z["day"][0],
                    last=z["day"][-1],
                    n=len(band),
                    dot=z["dotPair"][-1],
                    loading=z["loading"][-1],
                    turn=z["turn"][:, :, 2:4].nansum(0),
                    rank=z["pairRank"][-1],
                    other=z["trimmed"][-1],
                    withoutSeven=z["fixed"][-1],
                ),
            )
    z = stackmap(rows)
    rates0 = stackmap(snapshots)
    assert t.equal(z["day"], days) and t.equal(
        rates0["day"], days[clockpack["support"]]
    )
    publish(
        "adam",
        rates0,
        dict(
            n=len(snapshots),
            median=rates0["median"].double().nanmean((0, 3)),
            unresolved=rates0["undefined"].sum((0, 2, 3)),
            final=rates0["personal"][-1, 0, :, :, :3],
            error=rates0["maximum"].max(),
        ),
    )
    # Each interval is a two-endpoint identity. Separately account for connected increments.
    ix = t.searchsorted(days, T(rank_dates, I))
    assert (days[ix] == T(rank_dates, I)).all()
    field = z["vectors"][ix].double()
    pairturn = t.stack(
        [
            t.stack([op.turning(a, b) for a, b in zip(x, y)])
            for x, y in zip(field, field[1:])
        ]
    )
    along = z["turn"][:, 2, 2:4]
    drift = along.nan_to_num().cumsum(0)[ix].diff(dim=0)
    broken = (~along[:, 0].isfinite()).long().cumsum(0)[ix].diff()
    serial = dict(
        day=days,
        rank=z["pairRank"],
        dot=z["dotPair"],
        norm=z["norm"],
        loading=z["loading"],
        target=z["target"],
        other=z["trimmed"],
        fixed=z["fixed"],
        early=z["early"],
        rival=z["rival"],
        turn=z["turn"],
        step=z["stepNorm"],
    )
    for name, m0 in [
        ("raw", ~trio | trio),
        ("complement", ~trio),
        ("beyond", ~t.isin(ar(384), seven)),
    ]:
        origin, end0 = field[0, 2], field[-1, 2]
        serial[name + "End"] = op.turning(origin * m0, end0 * m0)
    publish(
        "movement",
        dict(**serial, ix=ix, pairturn=pairturn, drift=drift, broken=broken),
        dict(
            days=days[ix],
            dot=z["dotPair"][ix],
            other=z["trimmed"][ix],
            withoutSeven=z["fixed"][ix],
            rival=z["rival"][ix],
            direct=pairturn[:, 2, 2:4],
            connected=drift,
            breaks=broken,
            overall=serial["rawEnd"],
            ranks=z["pairRank"][ix],
            n=len(days),
            firstLocal=days[z["pairRank"] == 1].min(),
            losses=(z["pairRank"][days >= 2880] > 1).sum(),
        ),
    )
