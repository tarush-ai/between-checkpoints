"""Observational screen for neuronal roles."""


def role_screen(a, lex):
    r = []
    special = lex["special"]
    assert t.equal(special[:2], ids[focal])
    for k in (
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
    ):
        if "parentrank" + str(k) not in inputs:
            continue
        w = loadpart("rank" + str(k))
        basis = w["signedChannels"][t.searchsorted(ids, special)].double()
        unit = op.unit(basis[1])
        i = t.searchsorted(a["w"], T(k, I))
        assert a["w"][i] == k
        product = (
            a["signed"][i].double()
            * a["scale"][i].double()[:, special // 1536][:, None]
        )
        y = product @ basis
        signals = []
        for data in (
            y,
            y - (y @ unit)[..., None] * unit,
            product[:, :, 2:] @ basis[2:],
        ):
            q = op.unit(data)
            sim = q[:, 0] @ q[:, 1].T
            signals.append(
                t.stack(
                    [
                        sim.diag().mean(),
                        sim[~t.eye(6, device=dev, dtype=t.bool)].abs().mean(),
                        data.square().sum() / y.square().sum(),
                    ]
                )
            )
        r.append(
            dict(day=T(k, I), metric=t.stack(signals), contrast=product, aggregate=y)
        )
    z = stackmap(r)
    # Require both disjoint halves, same sign, sustained for three adjacent W.
    x = a["signed"].double()
    present = (x.abs().amin(2) > 1.5) & (x[:, :, 0] * x[:, :, 1] > 0)
    pairs = t.triu_indices(6, 6, offset=1, device=dev)
    sign = present * x[:, :, 0].sign()
    older = t.where((a["w"][8:] - a["w"][:-8]) == 8)[0] + 2
    persistent = (
        (sign[older] != 0)
        & (sign[older] == sign[older - 1])
        & (sign[older] == sign[older - 2])
    )
    at = persistent[:, pairs[0]] & persistent[:, pairs[1]]
    kept = t.stack([sign[older] == sign[older + j] for j in (4, 5, 6)]).all(0)
    survives = kept[:, pairs[0]].long() + kept[:, pairs[1]].long()
    slots = t.stack([(at & (survives == s)).sum((0, 1)) for s in (0, 1, 2)], 1)
    # Nonnormalized contrast histories and margins permit later review without reopening observations.
    publish(
        "independent",
        dict(**z, pairs=pairs, persistence=slots, ids=special),
        dict(
            day=z["day"],
            metrics=z["metric"],
            persistence=slots,
            ids=special,
            days=len(older),
        ),
    )


def menu_test(a, lex):
    # Retrospective. Estimate type win rates on one half, apply to the *same* unseen
    # menus in both periods. Restrict to common support and preserve all ties.
    dates = a["u"][:, None].expand(-1, 2).flatten()
    side = ar(len(dates)) % 2
    off = a["offers"].reshape(-1, 48).long()
    token = a["token"].reshape(-1, 2)
    elig = a["availability"].reshape(-1, 48)
    both = a["start"].all(-1).flatten() & a["eligible"].all(-1).flatten()
    assert t.equal(
        a["sameSite"].flatten()[both],
        (a["loc"].flatten(0, 1)[both, 0] == a["loc"].flatten(0, 1)[both, 1]),
    )
    reports = []
    for start, mid, late, end in [
        (6100, 9300, 12200, 15400),
        (8100, 10200, 11700, 13800),
        (12000, 15500, 24000, 27500),
    ]:
        eras = t.stack(
            [
                (dates >= start) & (dates < mid) & both,
                (dates >= late) & (dates < end) & both,
            ]
        )
        folds = []
        for half in range(2):
            train = eras & (side != half)
            exposures = t.stack(
                [t.bincount(off[sel][elig[sel]], minlength=65536) for sel in train]
            )
            wins = t.stack(
                [
                    t.stack(
                        [t.bincount(token[sel, j], minlength=65536) for j in range(2)]
                    )
                    for sel in train
                ]
            )
            scores = div(wins.double(), exposures[:, None])
            shared = exposures.amin(0) >= 2
            held = []
            for test in eras & (side == half):
                menu = off[test]
                offered = elig[test] & shared[menu]
                # Both real winners must have occurred twice on both training menus.
                valid = shared[token[test]].all(1) & (offered.sum(1) >= 3)
                rates = scores[:, :, menu].masked_fill(~offered, -1)
                # First maximum and ties deliberately separated.
                maximum = rates.amax(-1)
                tie = (rates == maximum[..., None]).sum(-1)
                top = menu[ar(len(menu)), rates.argmax(-1)]
                y = token[test].T
                exact = y[0] == y[1]
                complete = (tie == 1).all((0, 1)) & (maximum > 0).all((0, 1))
                vals = []
                for m in [valid, valid & complete]:
                    vals.append(
                        t.stack(
                            [
                                m.sum(),
                                (m & exact).sum(),
                                *((top[:, 0] == top[:, 1]) & m).sum(1),
                                *((top == y[None]) & m).sum(-1).flatten(),
                                *((top[0] == top[1]) & m).sum(-1),
                                (offered[m]).sum(),
                            ]
                        )
                    )
                held.append(t.stack(vals))
            folds.append(t.stack(held))
        z = t.stack(folds).sum(0)
        reports.append(
            dict(
                eras=T([start, mid, late, end], I),
                observed=eras.sum(1),
                hist=z,
                ratio=div(z[:, :, 1:].double(), z[:, :, :1]),
            )
        )
    result = stackmap(reports)
    publish("menus", result, result)


def exceptions(a, lex):
    u = a["u"]
    pos = a["loc"] % 2048
    win = a["contest"][:, 0, :, 0] == 24407
    late = u[:, None] >= 16000

    # No row IDs, examples, or token IDs leave the private packet.
    def report(sel):
        i, j = t.where(sel)
        return dict(
            n=len(i),
            eos=a["specialEOS"][i, j, 1].sum(),
            live=a["eligible"][i, j, 1].sum(),
            aligned=(a["sameSite"][i, j]).sum(),
            positions=dist(pos[i, j, 1]),
            share=dist(a["contest"][i, 0, j, 2]),
            startOther=a["start"][i, j, 0].sum(),
            peak=dist(a["peak"][i, j, 1]),
        )

    bad = win & (pos[:, :, 1] != 0) & late
    i, j = t.where(bad)
    table = dict(
        u=u[i],
        half=j,
        offset=pos[i, j, 1],
        eos=a["specialEOS"][i, j, 1],
        slot=a["eligible"][i, j, 1],
        peak=a["peak"][i, j, 1],
        power=a["power"][i, j, 1],
        share=a["contest"][i, 0, j, 2],
    )
    publish(
        "exceptions",
        table,
        dict(
            rare=report(bad),
            all=report(late & win),
            loss=report(late & ~win),
            illustrations={k: v[:20] for k, v in table.items() if k != "half"},
        ),
    )


def scrutinize():
    from_bio = packs("bio")
    a = catdict(
        from_bio,
        "u loc offers token start eligible specialEOS sameSite earlier peak contest polarity power lr specialSign specialSite".split(),
    )
    u = a["u"]
    witness = loadpart("exceptions")
    late = u[:, None] >= 16000
    site = a["loc"][:, :, 1]
    first = a["offers"].long().gather(-1, (site // 2048)[:, :, None]).squeeze(-1)
    win = a["contest"][:, 0, :, 0] == 24407
    match = first == a["token"][:, :, 1]
    at = site % 2048
    i, j = t.where(late & win & (at != 0))
    assert t.equal(witness["u"], u[i]) and t.equal(witness["half"], j)
    assert ((at == 0) <= match).all() and (a["earlier"] == 0).all()
    assert (at[i, j] == 1).all() and len(i) == 6
    q = t.stack(
        [
            u[i],
            at[i, j],
            match[i, j],
            (a["offers"][i, j] == first[i, j, None]).sum(1),
            a["specialEOS"][i, j, 1],
            a["eligible"][i, j, 1],
        ],
        1,
    )
    # How many other second-position peaks across the calendar also copy the first token?
    periods = []
    for lo, hi in [(1, 3000), (3000, 9600), (9600, 16000), (16000, N)]:
        sel = (u >= lo) & (u < hi)
        values = []
        for unit0 in [0, 1]:
            loc = a["loc"][:, :, unit0]
            tok0 = a["offers"].long().gather(-1, (loc // 2048)[:, :, None]).squeeze(-1)
            same = tok0 == a["token"][:, :, unit0]
            m = (loc % 2048 == 1) & sel[:, None]
            other = (loc % 2048 > 1) & sel[:, None]
            values.append(
                t.stack(
                    [
                        m.sum(),
                        (m & same).sum(),
                        (m & a["specialEOS"][:, :, unit0]).sum(),
                        other.sum(),
                        (other & same).sum(),
                    ]
                )
            )
        periods.append(t.stack(values))
    special = a["specialSite"]
    sign = a["specialSign"]
    rival = []
    for n, m in [(0, 1), (2, 3), (7, 3), (7, 8), (9, 10)]:
        common = (special[:, :, n] == special[:, :, m]) & late
        rival.append(
            t.stack(
                [
                    T(n, I),
                    T(m, I),
                    common.sum(),
                    (common & (sign[:, :, n] * sign[:, :, m] < 0)).sum(),
                    (common & (special[:, :, n] % 2048 == 0)).sum(),
                ]
            )
        )
    publish(
        "prefixaudit",
        dict(witness=q, periods=t.stack(periods), rival=t.stack(rival)),
        dict(witness=q, periods=t.stack(periods), rival=t.stack(rival)),
    )
    data = loadpart("copies")
    x = data["profile"]
    d = data["day"]
    tr = d < 9685
    te = d >= 19369
    mean = x[tr].mean(0)
    later = x[te].mean(0)
    frozen = mean.sign() * later
    loo = (frozen.sum() - frozen) / 15
    bins = []
    for k in range(0, 29053, 960):
        group = (d >= k) & (d < k + 960)
        if group.any():
            bins.append(
                t.stack(
                    [
                        T(k),
                        group.sum(),
                        (x[group] * mean.sign()).mean(),
                        (x[group] * mean.sign()).mean(1).median(),
                        x[group].abs().mean(),
                    ]
                )
            )
    check = t.stack(bins)
    # Equal weighting of lists, sign counted per list and same-W score distribution.
    points = (x[te] * mean.sign()).mean(1)
    publish(
        "turnover",
        dict(early=mean, late=later, omit=loo, bands=check, lateScores=points),
        dict(
            early=mean,
            late=later,
            switched=(frozen < 0).sum(),
            cosine=paired(mean, later),
            leave=dist(loo),
            negative=(points < 0).sum(),
            n=len(points),
            periods=check,
            quant=quant(points),
        ),
    )
