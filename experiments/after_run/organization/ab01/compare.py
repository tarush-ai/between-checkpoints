"""Reductions over committed CUDA tables alone. No additional archive scan."""


def packs(prefix):
    return [
        loadpart(p[6:])
        for p in sorted(
            (
                p
                for p in inputs
                if p.startswith("parent" + prefix) and p[6 + len(prefix) :].isdigit()
            ),
            key=lambda n: int(n[6 + len(prefix) :]),
        )
    ]


def catdict(d, keys):
    return {name: t.cat([p[name] for p in d if name in p]) for name in keys}


def copy_effects(clock):
    d = T(vis, I)
    c = arr("copy.bin").view(N, 6, 32)[d].double()
    costs = (c[:, :1] - c[:, 1:]).view(-1, 5, 2, 16)
    both = costs[:, 3] - costs[:, 0] - costs[:, 1]
    x = both[:, 0] - both[:, 1]
    assert t.allclose(x.mean(1), S["interaction"][d], rtol=1e-9, atol=1e-10)

    # Fixed lists, held-period signs, per-date sign re-selection and matched thinning.
    def level(a):
        return t.stack(
            [
                a.mean(),
                a.abs().mean(),
                a.mean(1).abs().mean(),
                a.mean(0).abs().mean(),
                (a > 0).double().mean(),
                a.square().mean().sqrt(),
            ]
        )

    early = x[d < 9685].mean(0).sign()
    mid = x[(d >= 9685) & (d < 19369)].mean(0).sign()
    bank = []
    info = []
    for name, select in [
        ("all", d >= 0),
        ("weights", t.isin(d, days)),
        ("restart", t.isin(d, clock["restartMap"])),
        ("public", ((d % 1250 == 0) & (d <= 28750)) | (d == 29042) | (d == 29052)),
    ]:
        t0 = d[select]
        u = x[select]
        individual = costs[select, 0, 0] - costs[select, 0, 1]
        q = individual.mean(1).argmin()
        report = dict(
            n=len(t0),
            minimum=t.stack([t0[q], individual[q].mean()]),
            all=level(u),
            stage=[],
        )
        for a, b in zip(stage_limits, stage_limits[1:]):
            m = (t0 >= a) & (t0 < b)
            v = u[m]
            if not len(v):
                continue
            report["stage"].append(
                dict(
                    n=len(v),
                    profile=level(v),
                    frozen=t.stack([(v * early).mean(), (v * mid).mean()]),
                    list=v.mean(0),
                )
            )
        info.append(report)
    idx = t.searchsorted(d, T([1940, 1945, 1955, 1960], I))
    assert t.equal(d[idx], T([1940, 1945, 1955, 1960], I))
    a = costs[idx, 0]
    r = (a[:, 0] - a[:, 1]).mean(1)
    w = (d >= 1940) & (d <= 1960)
    publish(
        "copies",
        dict(
            day=d,
            profile=x,
            estimated=costs[:, 0].mean(2),
            orientation=t.stack([early, mid]),
        ),
        dict(
            schedule=info,
            comparison=r,
            days=d[w],
            trace=(costs[w, 0, 0] - costs[w, 0, 1]).mean(1),
            counter=(a[2, 0] < a[0, 0]).sum(),
        ),
    )


def opportunity(a, lex, ix):
    win = a["token"][ix].view(-1, 2)
    pos = a["start"][ix].view(-1, 2)
    active = a["eligible"][ix].view(-1, 2)
    off = a["offers"][ix].long().view(-1, 48)
    choices = a["availability"][ix].view(-1, 48)
    common = pos.all(1) & active.all(1)
    if not common.any():
        return dict(halves=len(win), both=0)
    win, off, choices = win[common], off[common], choices[common]
    half = ar(len(common))[common] % 2
    # Compare actual winners with equally frequent, lexically matched offers, opposite half training.
    src = lex["space"].long() + 2 * lex["line"] + 4 * lex["title"] + 8 * lex["letters"]

    def flags(tok):
        return t.stack(
            [
                lex["space"][tok],
                lex["line"][tok],
                lex["letters"][tok],
                lex["title"][tok],
            ],
            -1,
        ).double()

    baseline = flags(off)[choices].mean(0)
    pairs = []
    for unit in range(2):
        tally = []
        for h in [0, 1]:
            train = half != h
            test = half == h
            if not train.any() or not test.any():
                continue
            exposure = t.bincount(off[train][choices[train]], minlength=65536)
            counts = t.bincount(win[train, unit], minlength=65536)
            y = win[test, unit]
            b = off[test]
            exact = (
                (exposure[y, None] == exposure[b])
                & (exposure[y, None] > 0)
                & (src[y, None] == src[b])
            )
            distinct = (y[:, None] != b) & choices[test]
            model = div(counts.double(), exposure)

            def accuracy(s, mask):
                ok0 = mask & distinct
                hit = (s == 0).double() * 0.5 + (s > 0).double()
                return t.stack([(hit * ok0).sum(), ok0.sum()])

            tally.append(
                t.stack(
                    [
                        accuracy(exposure[b] - exposure[y, None], t.ones_like(exact)),
                        accuracy(model[y, None] - model[b], exact),
                    ]
                )
            )
        if tally:
            pairs.append(t.stack(tally).sum(0))
    return dict(
        halves=len(common),
        both=common.sum(),
        wins=flags(win).mean(0),
        baseline=baseline,
        score=pairs,
        accuracy=[div(t0[:, 0], t0[:, 1]) for t0 in pairs],
        sameToken=(win[:, 0] == win[:, 1]).sum(),
        rows=a["sameSite"][ix].flatten()[common].sum(),
        differentFlags=(src[win[:, 0]] != src[win[:, 1]]).sum(),
    )


def clock_summary(a, clock):
    u = a["u"]
    d = u - 1
    start = a["start"]
    both = start.all(-1)
    agree = both & a["sameSite"]
    first = a["contest"][:, 0, :, 0] == 24407
    second = a["contest"][:, 1, :, 0] == 8999
    # Restrict to batch evaluated at W, distinct from the state produced by that batch.
    events = t.cat(
        [
            start.all(1),
            both.any(1, True),
            agree.any(1, True),
            first.any(1, True),
            second.any(1, True),
        ],
        1,
    )
    large = t.isin(d, days)
    restart = t.isin(d, clock["restartMap"])
    _, reports = calendar(d, events, restart)
    _, weight = calendar(d[large], events[large], restart[large])
    reports["weight"] = weight["observed"]
    bins = []
    for name, sel in [
        ("all", u > 0),
        ("weight", large),
        ("restart", restart),
        ("public", t.isin(d, T([*range(0, 28751, 1250), 29042, 29052], I))),
    ]:
        z = []
        for lo, hi in zip(stage_limits, stage_limits[1:]):
            idx = sel & (d >= lo) & (d < hi)
            if not idx.any():
                continue
            z.append(
                dict(
                    n=idx.sum(),
                    both=both[idx].sum(),
                    agree=agree[idx].sum(),
                    starts=start[idx].sum((0, 1)),
                    dominant=first[idx].sum(),
                    alternate=second[idx].sum(),
                    inactive=(~a["eligible"][idx] & start[idx]).sum((0, 1)),
                    crowd=a["crowd"][idx].double().mean((0, 1)),
                    single=a["specialEOS"][idx].sum((0, 1)),
                    powerRank=a["powerLarger"][idx].double().mean((0, 1)) + 1,
                    absolute=a["sensitivity"][idx].mean(0),
                    sample=a["sampleAbs"][idx].sum(0) / a["sampleN"][idx].sum(),
                )
            )
        bins.append(z)
    publish(
        "contests",
        dict(
            u=u,
            w=d,
            events=events,
            counts=both,
            agreement=agree,
            winner=first,
            second=second,
        ),
        dict(
            schedule=reports,
            bins=bins,
            earlier=a["earlier"].sum((0, 1)),
            earlierLive=(a["earlierLive"] * a["eligible"]).sum((0, 1)),
            ties=(a["crowd"][:, :, 1] > 1).sum(),
        ),
    )


def rivals(lex):
    rows = []
    target_ids = T([8999, 24407], I)
    for k in [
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
    ]:
        if "parentpeers" + str(k) not in inputs:
            continue
        p = loadpart("peers" + str(k))
        matrix = loadpart("rank" + str(k))
        vals = p["stats"].double()
        assert t.equal(matrix["physical"], ids)
        drivers = t.stack(
            [
                vals[0],
                vals[1].log1p(),
                matrix["loading"].double(),
                matrix["writerNorm"].double(),
            ],
            1,
        )
        # Same layer and a fixed caliper, before reading pair cosine. Report empty support.
        same = blocks[:, None] == blocks[focal]
        stringent = (
            (drivers[:, None] - drivers[focal]).abs() <= T([0.1, 0.5, 0.05, 0.2])
        ).all(2) & same
        dist0 = (
            (((drivers[:, None] - drivers[focal]) / T([0.1, 0.5, 0.05, 0.2])) ** 2)
            .sum(2)
            .sqrt()
        )
        peer = dist0.masked_fill(~same | t.isin(ids, target_ids)[:, None], t.inf).topk(
            32, dim=0, largest=False
        )
        near0 = peer.indices.T
        tail = matrix["rawTail"]
        i = t.searchsorted(ids, tail[:, 0].long())
        j = t.searchsorted(ids, tail[:, 1].long())
        disjoint = (~t.isin(i, focal)) & (~t.isin(j, focal))
        v = t.isin(i, near0[0]) & t.isin(j, near0[1])
        signed = 1 - 2 * vals[4]
        orientation = (signed[i] * signed[j] * tail[:, 2]).sign()
        rank = tail[:, 2].abs()
        leads = []
        for sign in (-1, 1):
            ix = t.where(disjoint & (tail[:, 2].sign() == sign))[0]
            if not len(ix):
                leads.append(T([t.nan] * 8))
                continue
            h = ix[rank[ix].argmax()]
            leads.append(
                t.cat(
                    [
                        tail[h],
                        vals[0, Tidx(i[h], j[h])],
                        vals[1, Tidx(i[h], j[h])],
                        orientation[h, None],
                    ]
                )
            )
        rows.append(
            dict(
                day=T(k, I),
                n=T(len(p["u"]), I),
                tail=T(len(tail), I),
                matched=stringent.sum(0) - 1,
                nearest=ids[near0],
                distance=peer.values[:3].T,
                high=t.stack([(tail[v, 2] < 0).sum(), (tail[v, 2] > 0).sum()]),
                opposition=t.stack([(orientation == z).sum() for z in (-1, 0, 1)]),
                leaders=t.stack(leads),
                features=drivers[focal],
                personal=vals[:, focal],
            )
        )
    table = stackmap(rows)
    publish(
        "rivals",
        table,
        {k: v for k, v in table.items() if k not in ("nearest", "personal")},
    )


def Tidx(a, b):
    return t.stack([a, b])


def change(a, lex, m, clock):
    # Match the same chronological rows by actual U. Four updates in either direction.
    u = a["u"]
    k = a["w"]
    x = a["sites"].double()
    fixed = t.searchsorted(k, u)
    assert (k[fixed] == u).all() and (k[fixed - 1] == u - 1).all()
    dr = (x[fixed] - x[fixed - 1]).norm(dim=1)
    base = div(dr, x[fixed - 1].norm(dim=1))
    signal = a["signed"].double()
    active = (signal.abs().amin(2) > 1.5) & (signal[:, :, 0] * signal[:, :, 1] > 0)
    dual = active.sum(1) >= 2
    assert t.equal(dual[:, :2], a["screened"])
    # Frozen divisors from W9600, same pair and hosts. This is a retrospective threshold control.
    ref = t.searchsorted(k, T(9600, I))
    scaled = (
        signal
        * a["scale"][:, :, None, lex["special"] // 1536]
        / a["scale"][ref][:, lex["special"] // 1536][None, :, None]
    )
    fixeddual = (
        (scaled.abs().amin(2) > 1.5) & (scaled[:, :, 0] * scaled[:, :, 1] > 0)
    ).sum(1) >= 2
    n = t.searchsorted(k, T([15450, 15455, 15460], I))
    idx = t.where((u[4:-4] - u[:-8] == 4) & (u[8:] - u[4:-4] == 4))[0] + 4
    loss = a["loss"].double()
    grad = a["slices"][:, 0].double().norm(dim=1)
    # Within 128-clock bands, compare high gradients with quiet updates matched on loss, LR and movement of other units.
    common = a["specialMove"][:, :, 2:].double().norm(dim=(1, 2))
    spans = []
    for slot in range(2):
        for start, stop in zip(stage_limits, stage_limits[1:]):
            keep = idx[(u[idx] >= start) & (u[idx] < stop)]
            order = grad[keep, slot].argsort()
            high = keep[order[-max(1, len(order) // 20) :]]
            low = keep[order[len(order) // 4 : len(order) // 2]]
            co = t.stack([loss, a["lr"].double(), common], 1)
            co = (co - co[keep].mean(0)) / co[keep].std(0).clamp_min(1e-12)
            delta = t.cdist(co[high], co[low])
            match = (u[high, None] - u[low]).abs()
            cost = delta.masked_fill(
                (match > 128) | (match < 9) | (gaps[u[high, None]] != gaps[u[low]]),
                t.inf,
            )
            keep = cost.amin(1).isfinite()
            control = low[cost.argmin(1)[keep]]
            high = high[keep]

            def windows(y):
                return base[y[:, None] + ar(9) - 4, slot].mean(0)

            spans.append(
                dict(
                    n=T(len(high), I),
                    unique=T(control.unique().numel(), I),
                    shock=windows(high),
                    quiet=windows(control),
                    distance=cost.amin(1)[keep].median(),
                    timing=corr(
                        grad[high, slot, None], base[high[:, None] + ar(9) - 4, slot]
                    ),
                )
            )
    r = stackmap(spans)
    # B1 crowd around the C193 exception, with symmetric flanks on visible support.
    flanks = []
    for date in (7680, 7920, 8160):
        before = (u <= date) & (u > date - 48) & (gaps[u - 1] == gaps[date])
        after = (u > date) & (u <= date + 48) & (gaps[u] == gaps[date])

        def part(sel):
            return t.cat([sel.sum().view(1), a["crowd"][sel].double().mean((0, 1))])

        flanks.append(t.stack([part(before), part(after)]))
    # Competition agreement vs each writer turning. Keep real support, quiet and loud intervals.
    left = t.searchsorted(days, u - 1, right=True) - 1
    end = (left + 1).clamp_max(len(days) - 1)
    use = (days[end] - days[left] == 20) & (gaps[days[left]] == gaps[days[end]])
    activity = m["step"][end, 2].double().norm(dim=1)
    z = a["start"].all(-1)
    matched = []
    for start, stop in zip(stage_limits, stage_limits[1:]):
        b = use & (u >= start) & (u < stop)
        cut = t.quantile(activity[b], T([0.25, 0.75]))

        def classify(take):
            v = take[:, None] & z
            return t.stack(
                [
                    take.sum(),
                    v.sum(),
                    (v & a["sameSite"]).sum(),
                    activity[take].mean(),
                    a["lr"][take].mean(),
                ]
            )

        matched.append(
            t.stack(
                [classify(b & (activity <= cut[0])), classify(b & (activity >= cut[1]))]
            )
        )
    publish(
        "shocks",
        dict(
            **r,
            day=k,
            u=u,
            dual=dual,
            fixed=fixeddual,
            motion=base,
            flanks=t.stack(flanks),
            changes=t.stack(matched),
        ),
        dict(
            **r,
            dual=dual.sum(0),
            fixed=fixeddual.sum(0),
            overlap=(dual & fixeddual).sum(0),
            special=lex["special"],
            dates=k[n],
            control=signal[n, 4, :, -1].mean(1),
            flanks=t.stack(flanks),
            motion=t.stack(matched),
        ),
    )


def run_combine():
    clock = loadpart("clocks")
    if "parentleverage" in inputs:
        probe_leverage(clock)
        return
    if "parentprefix0" in inputs:
        follow()
        return
    if "parentexceptions" in inputs:
        scrutinize()
        return
    if "parentboundary" in inputs:
        run_figures()
        return
    if "parentpanelgrid" in inputs:
        rescore(clock)
        return
    copy_effects(clock)
    lex = loadpart("lexicon")
    m = loadpart("movement")
    bio = packs("bio")
    a = catdict(
        bio,
        "w sites signed scale dual screened u token loc start sameSite polarity peak power eligible sampleN sampleAbs sensitivity peakLarger powerLarger earlier earlierLive offers availability slices crowd contest specialSite specialEOS specialPower specialE specialMove specialGrad lr loss specialSign".split(),
    )
    assert t.equal(a["w"], T(vis, I)) and t.equal(a["u"], timescope(1) + 1)
    clock_summary(a, clock)
    exceptions(a, lex)
    lexp = {}
    for k in [0, 1000, 2200, 3000, 4300, 9500, 14000, 19000, 25000, 28380]:
        ix = (a["u"] >= k) & (a["u"] < k + 512)
        lexp[str(k)] = opportunity(a, lex, ix)
    group = []
    for lo, hi in zip(stage_limits, stage_limits[1:]):
        ix = (a["u"] >= lo) & (a["u"] < hi)
        group.append(
            dict(
                starts=(a["specialSite"][ix] % 2048 == 0).sum((0, 1)),
                negative=(a["specialSign"][ix] < 0).sum((0, 1)),
                n=2 * ix.sum(),
                power=a["specialPower"][ix].double().mean((0, 1)),
                sensitivity=a["specialE"][ix].double().mean(0),
            )
        )
    publish(
        "offers",
        dict(u=a["u"], start=a["start"], special=lex["special"]),
        dict(reports=lexp, special=lex["special"], peers=group),
    )
    rivals(lex)
    menu_test(a, lex)
    role_screen(a, lex)
    change(a, lex, m, clock)


def recombine(a, b):
    # Ordered date pairs. Old/new FP32 gates retained independently of positive FP64 operands.
    x, y = a["start"].abs(), b["start"].abs()
    s, h = a["scale"], b["scale"]

    def local(x, s):
        return x > 100 * s

    old = local(x, s)
    new = local(y, h)
    num = local(y, s)
    den = local(x, h)
    cell = 2 * num.long() + den.long()
    valid = (x > 0) & (y > 0) & (s > 0) & (h > 0)
    boundary = (old != (x.double() > 100 * s.double())) | (
        new != (y.double() > 100 * h.double())
    )

    def classify(enter, leave, code, shrink, mask, red):
        def stats(event):
            return t.stack(
                [
                    event.sum(red),
                    (event & ~mask).sum(red),
                    (event & shrink & mask).sum(red),
                    *[(event & mask & (code == j)).sum(red) for j in range(4)],
                ],
                -1,
            )

        return t.stack([stats(enter), stats(leave)], -2)

    shrink = (x > y) & (s > h)
    local_stats = classify(~old & new, old & ~new, cell, shrink, valid, 1)

    # For compound switches distribute changes in other gates explicitly.
    def comp(threshold, p):
        return (
            (threshold & p["peak"] & p["higher"]).all(-1) & p["stable"] & p["rare"]
        )[:, :, 6:14].all(-1)

    oldjoint = comp(old, a)
    newjoint = comp(new, b)
    assert t.equal(oldjoint, a["joint"]) and t.equal(newjoint, b["joint"])
    enters = ~oldjoint & newjoint
    exits = oldjoint & ~newjoint
    # Keep rarity, location, endpoint and signed-proportion criteria coherent at each chosen date.
    hybrid = t.stack([comp(z, p) for z in [old, num, den, new] for p in [a, b]], -1)
    assert t.equal(hybrid[..., 0], oldjoint) and t.equal(hybrid[..., -1], newjoint)
    # Both arms refer to the other gates held at their destination date.
    status = []
    for event in (enters, exits):
        status.append((event[:, :, None] & hybrid).sum(1))
    compound = classify(
        enters,
        exits,
        2 * comp(num, b).long() + comp(den, b).long(),
        shrink[:, :, 13, 2],
        valid[:, :, 6:14].all((2, 3)),
        1,
    )

    def limiting(x, s):
        ratio = (x / s)[:, :, 6:14, 2]
        return ratio.argmin(2)

    i, j = limiting(x, s), limiting(y, h)
    return dict(
        local=local_stats,
        compound=compound,
        gates=t.stack(status, 1),
        boundary=boundary.sum(1),
        reversal=(((a["start"] * b["start"]) < 0) & (old ^ new)).sum(1),
        change=t.stack(
            [
                (i != j).sum(1),
                ((i != j) & enters).sum(1),
                ((j == 7) & enters).sum(1),
                ((j == 7) & exits).sum(1),
            ],
            1,
        ),
    )


def rescore(clock):
    anchors = loadpart("panelgrid")
    parts = packs("band") + [anchors]
    compare_secants(parts[:-1], clock)
    values = catdict(parts, anchors.keys())
    ix = values["day"].argsort()
    q = {k: v[ix] for k, v in values.items()}
    assert t.equal(q["day"], days) and t.equal(q["joint"].sum(1), clock["counts"][:, 6])
    layers(q)
    # All 384 post-block majority histories and visibility-aware qualification.
    fraction = q["above"]
    good = fraction > 64
    full = t.isin(days, clock["restartMap"])
    okedge = gaps[days].diff() == 0
    first = t.where(good, days[:, None, None], N).amin(0)
    p = q["allratio"].amax(0)
    new = good.any((0, 1))
    idx = t.where(new)[0]
    seen = good[full].any((0, 1))
    complete = (
        good[1:-1] & ~good[:-2] & ~good[2:] & (okedge[1:] & okedge[:-1])[:, None, None]
    ).sum(0)
    publish(
        "fullaxes",
        dict(first=first, maximum=p, transient=complete, day=days, edge=okedge),
        dict(
            majority=idx,
            layers=good.any(0).sum(0)[idx],
            first=first[:, idx],
            unseen=t.where(new & ~seen)[0],
            isolated=complete[:, idx],
            peakOutside=p[:, ~new].max(),
        ),
    )

    def slice0(i):
        return {
            k: q[k][i]
            for k in ("start", "scale", "peak", "higher", "stable", "rare", "joint")
        }

    pieces = []
    valid = t.where(okedge)[0]
    for group in valid.split(80):
        pieces.append(recombine(slice0(group), slice0(group + 1)))
    data = catdict(pieces, pieces[0].keys())
    target = T([11240, 24660], I)
    l = t.searchsorted(days, target)
    assert t.equal(days[l], target)
    long = recombine(slice0(l[:1]), slice0(l[1:]))
    prior = t.searchsorted(days, T(24640, I))
    gate = q["joint"].sum(1) > 64
    edge = (gate[1:] ^ gate[:-1]) & okedge
    events = t.where(edge)[0]
    picked = t.searchsorted(valid, events)
    publish(
        "entries",
        dict(
            **data,
            day=days[valid + 1],
            previous=days[valid],
            **{"long" + k: v for k, v in long.items()},
        ),
        dict(
            n=len(valid),
            at=days[events + 1],
            previous=days[events],
            majorities=q["joint"][events + 1].sum(1),
            adjacent=data["local"].sum(0)[13, 2],
            compound=data["compound"].sum(0),
            allgates=data["gates"].sum(0),
            switch=data["change"].sum(0),
            turn=data["compound"][picked],
            turnLocal=data["local"][picked, 13, 2],
            long=long["compound"],
            longLocal=long["local"][:, 13, 2],
            longGates=long["gates"],
            longSwitch=long["change"],
            zeros=data["local"][..., 1].sum(),
            boundaries=data["boundary"].sum(),
            reversal=data["reversal"].sum(),
            flanks=t.stack([days[prior], days[prior + 1]]),
            longGaps=gaps[target].diff(),
        ),
    )
    y = q["start"].abs()

    def decide(scale):
        hit = (y > 100 * scale) & q["peak"] & q["higher"]
        alone = hit[:, :, 6:14, 2].all(-1)
        joint = (hit.all(-1) & q["stable"] & q["rare"])[:, :, 6:14].all(-1)
        return t.stack([alone.sum(1), joint.sum(1), (alone ^ joint).sum(1)], 1)

    scales = (
        [q["scale"]]
        + [q["alt"][:, :, :, j : j + 1] for j in range(4)]
        + [q["scale"][l[0]], q["scale"][-1]]
    )
    history = t.stack([decide(s) for s in scales], 1)
    cal, brief = calendar(days, history[:, :, 1] > 64, full)
    publish(
        "background",
        dict(history=history, day=days, **cal),
        dict(
            schedule=brief,
            terminal=history[-1],
            differences=(history[:, :, 2] > 0).sum(0),
            maxChange=history[:, :, 2].amax(0),
        ),
    )
    budget = q["budget"]
    slopes = q["slope"]
    stage = budget[:, 0]
    turning = t.stack(
        [
            stage[:, 0] > 0.9,
            stage[:, 6] < 0.5,
            stage[:, 6] < 0.2,
            stage[:, 7] < 0.2,
            (slopes[:, 0] + 1).abs() < 0.2,
            stage[:, 5] > 0.01,
            budget[:, 1, 6] < 1,
            budget[:, 2, 6] < 1,
            budget[:, 3, 6] < 0.5,
        ],
        1,
    )
    schedules, brief = calendar(days, turning, full)
    i = stage[:, 6].argmin()
    j = stage[:, 7].argmin()
    # Signed calibration and direction should be compared, not just losses.
    k = (stage[:, 1] + stage[:, 2]).abs().argmax()
    spot = t.cat(
        [
            t.stack([i, j, k]),
            t.searchsorted(
                days, T([4320, 6960, 9600, 14400, 19200, 24660, 24840, 29052], I)
            ),
        ]
    )
    publish(
        "development",
        dict(**schedules, day=days, budget=budget, slope=slopes, factor=q["factor"]),
        dict(
            schedule=brief,
            witness=days[spot],
            budget=stage[spot],
            slope=slopes[spot],
            factor=q["factor"][spot],
            minimum=days[stage.argmin(0)],
            maximum=days[stage.argmax(0)],
            late=budget[days >= 19369].mean(0),
        ),
    )


def compare_secants(parts, clock):
    data = catdict(parts, "day secant branches coords errors".split())
    k = data["day"]
    assert t.equal(k, days[~t.isin(days, T(ds.HOST_DAYS, I))])
    s = data["secant"]
    obs = s[:, :, 1]
    loc = s[:, :, 3]
    direct = s[:, :, 4]
    outside = s[:, :, 7]
    assert t.allclose(s[:, :, 4:].sum(2), obs, atol=1e-8, rtol=1e-8)
    # Distinguish normalization from coordinate-specific numerator changes.
    branches = data["branches"]
    beyond = branches[:, :, 3].sum(3)
    idx = t.searchsorted(
        k, T([980, 2380, 4300, 6940, 9580, 14380, 19180, 24820, 29040], I)
    ).clamp_max(len(k) - 1)
    late = k >= 19369
    signs = t.stack(
        [
            (obs < 0) & (loc > 0),
            (obs < -0.5) & (loc > 0.5),
            (obs < -0.5) & (direct > 0.5),
            (obs - outside > 0) & (obs < 0),
            (obs - beyond[:, :, 1] > 0) & (obs < 0),
        ],
        2,
    )
    quantiles = T([0.0, 0.1, 0.5, 0.9, 1.0])
    coord = data["coords"].sum(1)
    masks = t.isin(ar(384), T([315, 343, 270, 65, 332, 131, 248], I))
    rem = coord[:, ~masks]
    assert t.allclose(rem.sum(1), outside[:, 0], atol=1e-8, rtol=1e-8)
    order = rem.argsort(1)
    top = rem.gather(1, order[:, :10])
    # Compare sign stability of candidates selected without the endpoint.
    mid = (k >= 9685) & ~late
    ref = rem[mid].mean(0).argsort()[:10]
    lead = rem[late].mean(0).argsort()[:10]
    remain = t.stack(
        [obs[:, 0] - top[:, :n].sum(1) for n in (1, 5, 10)]
        + [obs[:, 0] - rem[:, ref].sum(1)],
        1,
    )
    bundle = t.stack(
        [
            top[:, 0],
            top.sum(1),
            outside[:, 0],
            rem.clamp_min(0).sum(1),
            (rem < 0).sum(1),
            (rem.abs().sum(1) ** 2) / rem.square().sum(1),
        ],
        1,
    )

    def group(ix):
        return dict(
            n=ix.sum(),
            signs=signs[ix].sum(0),
            mean=s[ix].mean(0),
            bounds=t.quantile(s[ix, 0], quantiles, 0),
            split=branches[ix, 0].mean(0),
            extent=t.quantile(bundle[ix], quantiles, 0),
            negative=(remain[ix] < 0).sum(0),
            frozen=rem[ix][:, ref].mean(0),
            post=rem[ix][:, lead].mean(0),
        )

    # Compare local sensitivity, finite variation and signed C193 contribution.
    err = (loc - direct).abs()
    watch = t.where((k >= 7800) & (k <= 8040))[0]
    topgap = err[:, 0].topk(8).indices
    see = t.cat([watch, topgap])
    publish(
        "excursion",
        dict(day=k, error=err, c193=coord[:, 193]),
        dict(
            day=k[see],
            error=err[see],
            observed=obs[see],
            local=loc[see],
            c193=coord[see, 193],
            rank=(coord[see].abs() > coord[see, 193, None].abs()).sum(1) + 1,
            q=t.quantile(err, quantiles, 0),
            frozen=remain[see, 3],
        ),
    )
    publish(
        "secants",
        dict(**data, signs=signs, remain=remain, extent=bundle, mask=masks),
        dict(
            day=k[idx],
            sample=s[idx],
            endpoint=branches[-1],
            error=data["errors"].amax(0),
            gap=(obs - s[:, :, 2]).abs().amax(0),
            early=group(k < 9685),
            mid=group(mid),
            late=group(late),
            selected=ar(384)[~masks][ref],
            later=ar(384)[~masks][lead],
            top=ar(384)[~masks][order[-1, :10]],
            value=top[-1],
            after=remain[-1],
            extent=bundle[-1],
        ),
    )


def layers(q):
    obs = packs("anchor")
    assert len(obs) == 11
    x = stackmap(
        [
            {
                k: v[k]
                for k in (
                    "day",
                    "readers",
                    "levels",
                    "heldPC",
                    "triovariationGram",
                    "triovariationShare",
                    "triomeanShare",
                    "triovariationError",
                    "trioProjection",
                    "peerfocal",
                    "peerrank",
                    "response15",
                )
            }
            for v in obs
        ]
    )
    gram = x["triovariationGram"]
    share = x["triovariationShare"]
    # Residual covariance of sublayer terms orthogonal to true target.
    rem = gram - share[:, :, None] * share[:, None]
    ref = rem[:, 12]
    non = t.where(ar(33) != 12)[0]
    small = non[ref[:, non].argmin(1)]
    largest = share.argmax(1)
    dates = x["day"]
    z = t.searchsorted(days, dates)
    assert t.equal(days[z], dates)
    assert t.allclose(share.sum(1), t.ones_like(share[:, 0]), atol=1e-9, rtol=1e-9)
    rate = q["allratio"][:, 1]
    b1 = rate.amax(0)
    special = T([315, 343, 270, 65, 332, 131, 248, 193], I)
    sel = t.searchsorted(days, T([7680, 7920, 8160], I))
    # First boundary with a centered writer projection over .90. No requirement to remain there.
    proj = x["levels"][:, 0]
    crossing = t.where(proj > 0.90, ar(32), 32).amin(2)
    path = x["trioProjection"]
    assert t.allclose(path, proj[:, 1], atol=1e-8, rtol=1e-8)
    publish(
        "layers",
        dict(**x, covariance=rem, crossing=crossing),
        dict(
            day=dates,
            first=crossing,
            current=path[:, [0, 6, 7, 8, 10, 11, 12, 13, 20, 31]],
            b1=x["readers"][:, 1, 0],
            onset=days[sel],
            local=rate[sel][:, special],
            maxima=b1[special],
            ceiling=b1.max(),
            axis=b1.argmax(),
            at=days[rate[:, b1.argmax()].argmax()],
            focal=x["peerfocal"],
            rank=x["peerrank"],
            dominant=largest,
            opposed=small,
            lowest=ref[ar(len(obs)), small],
            debt=ref[:, [8, 12, 13]],
            closure=x["triovariationError"].max(),
            slopes=x["response15"][:, 0],
            held=x["heldPC"][:, 0],
        ),
    )


def follow():
    prompts, _ = original_panel()
    rows = []
    for k in ds.HOST_DAYS:
        p = loadpart("prefix" + str(k))
        z = p["profile"]
        h = prompts[p["hosts"], 0]
        # Signed within-host ratio, 32 equal post-break positions on either arm.
        assert (h != p["donor"]).all()
        assert (z[0, :, 0] != 0).all()
        r = t.stack([z[1, :, 1:33], z[3, :, 32:64], z[2, :, 1:33]]) / z[0, :, None, 0]
        once = ~(h[:, None] == h[None]).tril(-1).any(-1)
        # Three consecutive responses at or above half the signed clean amplitude.
        minimum = r.unfold(2, 3, 1).amin(-1)
        dates = t.where(
            minimum[:, None] >= T([0.5, 0.9])[None, :, None, None, None],
            ar(30)[None, None, None, :, None] + 1,
            33,
        ).amin(3)

        def sample(m):
            d = dates[:, :, m]
            s = r[:, m]
            return dict(
                earliest=d.median(2).values,
                censored=(d == 33).sum(2),
                earlier=(d[1] < d[0]).sum(1),
                later=(d[1] > d[0]).sum(1),
                signed=s.median(1).values,
                near=(s[:, :, 0].abs() < 0.01).sum(1),
                reversed=(s[:, :, 0] < 0).sum(1),
                offer=(s[1, :, 3] > s[0, :, 3]).sum(0),
                count=m.sum(),
                fully=(s[:, :, -3:].amin(2) >= 0.9).sum(1),
            )

        rows.append(
            dict(
                day=T(k, I),
                dates=dates,
                **sample(once | ~once),
                **{"one" + n: v for n, v in sample(once).items()},
            )
        )
    y = stackmap(rows)
    use = T([0, 1, 3, 7, 11, 14, 19, 23, 29, 31], I)
    publish(
        "recovery",
        y,
        dict(
            day=y["day"],
            half=y["earliest"][:, :2, 0],
            earlier=y["earlier"][:, 0],
            later=y["later"][:, 0],
            censored=y["censored"][:, :2, 0],
            lag=use + 1,
            profile=y["signed"][-1, :, use],
            end={
                n: v[-1]
                for n, v in y.items()
                if n not in ("dates", "signed", "onesigned")
            },
        ),
    )
    x = loadpart("layers")
    gram = x["triovariationGram"]
    c = x["covariance"]
    s = x["triovariationShare"]
    # Same-sample linear fits without free combination weights, reconstructed from the Gram matrix.
    a, b = 8, 12
    cross = c[:, a, b]
    error = c.diagonal(dim1=1, dim2=2)
    ratio = cross / (error[:, a] * error[:, b]).sqrt()
    upper = t.triu_indices(33, 33, 1, device=dev)
    ij = c[:, upper[0], upper[1]]
    coeff = s[:, a] + s[:, b]
    joint = error[:, a] + error[:, b] + 2 * cross
    gain = coeff.square() / (joint + coeff.square())
    ind = s.square() / gram.diagonal(dim1=1, dim2=2)
    # Omitting any two components gives an identity-based cost in the full decomposition.
    lost = error[:, upper[0]] + error[:, upper[1]] + 2 * ij
    loading = 1 - s[:, upper[0]] - s[:, upper[1]]
    loss = lost / (lost + loading.square())
    own = joint / (joint + (1 - coeff).square())
    unit = error / (error + (1 - s).square())
    # Compare B3 with both the focal term alone and the rest of B5.
    assert c.sum(2).abs().max() < 1e-8
    share = t.stack(
        [
            s[:, a],
            s[:, b],
            s[:, 13],
            error[:, a],
            error[:, b],
            cross,
            ratio,
            ind[:, a],
            ind[:, b],
            gain,
            unit[:, a],
            unit[:, b],
            own,
            (ij < cross[:, None] - 1e-10).sum(1) + 1,
            c[:, a, 13],
            c[:, b, 13],
        ],
        1,
    )
    publish(
        "pairing",
        dict(day=x["day"], details=share, unexplained=loss, cost=unit, indices=upper),
        dict(day=x["day"], data=share, n=len(ij[0]), sumError=c.sum(2).abs().max()),
    )
    leverage()


def leverage():
    # B14 output is a measured proxy, preceding the last attention operation.
    parts = packs("band") + [loadpart("panelgrid")]
    q = catdict(parts, ["day", "start", "joint", "budget", "scale", "factor"])
    order = q["day"].argsort()
    q = {n: v[order] for n, v in q.items()}
    assert t.equal(q["day"], days)
    sec = loadpart("secants")
    idx = t.searchsorted(days, sec["day"])
    large = q["start"].double()
    c = large - large.mean(1, True)
    concentrations = c.square().sum(3)
    distribution = concentrations / concentrations.sum(1, True)
    top = distribution.topk(13, dim=1)
    peak = top.values[:, 0]
    total = top.values.sum(1)
    witness = top.indices[:, 0, 14]
    strongest = distribution[ar(len(days)), witness]
    selected = days[t.where(peak[:, 14] == peak[:, 14].max())[0]]
    ex = sec["secant"]
    err = (ex[:, :, 3] - ex[:, :, 4]).abs()
    weight = loadpart("movement")
    ranks = t.stack([T(ds.HOST_DAYS, I), t.searchsorted(days, T(ds.HOST_DAYS, I))], 1)
    z = t.searchsorted(
        sec["day"],
        T(
            [7900, 7920, 7940, 19560, 19800, 22280, 22300, 22320, 22340, 22360, 29040],
            I,
        ),
    )
    j = idx[z]

    def data(m):
        return t.stack(
            [
                m.sum(),
                (err[m, 0] > 0.1).sum(),
                (err[m, 2] > 0.1).sum(),
                peak[idx[m], 14].median(),
                err[m, 0].median(),
                err[m, 2].median(),
                q["budget"][idx[m], 0, 6].median(),
            ]
        )

    groups = t.stack(
        [
            data(flag)
            for flag in [
                peak[idx, 14] < 0.10,
                (peak[idx, 14] >= 0.10) & (peak[idx, 14] < 0.25),
                peak[idx, 14] >= 0.25,
            ]
        ]
    )
    # Suffix-independent fits and current products split the two linear inputs.
    h = ranks[:, 1]
    publish(
        "leverage",
        dict(
            day=days,
            highest=peak,
            thirteen=total,
            dominant=witness,
            depth=strongest,
            groups=groups,
        ),
        dict(
            peak=selected,
            day=days[j],
            neighbors=gaps[days[j]].diff(),
            largest=peak[j, 14],
            thirteen=total[j, 14],
            depth=strongest[j][:, [0, 1, 2, 3, 4, 5, 6, 13, 14, 15]],
            joint=q["joint"][j].sum(1),
            groups=groups,
            share=q["budget"][j, 0, 8],
            rem=q["budget"][j, 0, 6],
            residual=q["budget"][j, 3, 6],
            equal=(witness[j, None] == witness[j][None]).long(),
            obs=ex[z, :, 1],
            dev=err[z],
            norm=weight["norm"][h],
            loading=weight["loading"][h],
            prod=q["factor"][h],
            history=days[h],
        ),
    )


def probe_leverage(clock):
    hosts, _ = original_panel()
    token = hosts[:, 0]
    ones = ~(token[:, None] == token[None, :]).tril(-1).any(-1)
    y = loadpart("leverage")
    v = y["dominant"]
    # Follow the token dominating centered B14 energy at W19560, even on dates when it is ordinary.
    focalpos = t.searchsorted(days, T([19560, 22320], I))
    assert (days[focalpos] == T([19560, 22320], I)).all()
    subjects = token[v[focalpos]]
    q = catdict(
        packs("band") + [loadpart("panelgrid")],
        ["day", "start", "higher", "peak", "scale", "joint", "otherStart"],
    )
    ix = q["day"].argsort()
    assert t.equal(q["day"][ix], days)
    q = {n: m[ix] for n, m in q.items()}
    a = q["start"].double()
    c = a - a.mean(1, True)
    sq = c.square().sum(3)
    f = sq / sq.sum(1, True)
    assert t.allclose(f.amax(1), y["highest"])
    nm = token[None] == subjects[:, None]
    # No retained text, decoded token or individual example leaves the role.
    keep = t.cat([t.ones_like(ones)[None], ones[None], ~nm], 0)
    hit = ((q["start"].abs() > 100 * q["scale"]) & q["peak"] & q["higher"])[
        :, :, 6:14
    ].all(2)
    assert t.equal(hit.sum(1), clock["counts"][:, :3])
    support = keep.sum(1)
    ct = t.einsum("mh,dhc->dmc", keep.double(), hit.double())
    maj = ct > support[None, :, None] / 2
    first = t.where(maj, days[:, None, None], N).amin(0)
    # Complete deletion curve over types, count how many omissions advance or delay a majority.
    others = token[ones, None] != token[None]
    influence = (
        t.einsum("mh,dhc->dmc", others.double(), hit.double())
        > others.sum(1)[None, :, None] / 2
    )
    every = t.where(influence, days[:, None, None], N).amin(0)
    points = t.searchsorted(
        days,
        T(
            [
                19200,
                19520,
                19560,
                19620,
                19640,
                19680,
                19800,
                20000,
                22300,
                22320,
                22340,
                29052,
            ],
            I,
        ),
    )
    indices = points.clamp_max(len(days) - 1)
    pooled = t.einsum("dhl,mh->dml", f, nm.double())
    compare = f[:, v[focalpos], :]
    z = pooled[:, :, 14] > 0.5
    # Separate duplicated token types from several unrelated leverage points.
    popularity = (token[None] == token[:, None]).sum(1)
    high = sq[:, :, 14].topk(13).indices
    coll = token[high]
    unique = (~(coll[:, :, None] == coll[:, None]).tril(-1).any(-1)).sum(1)
    d = days[indices]
    # Historical offers and victories of these exact token types on eligible halves.
    native = catdict(
        packs("bio"),
        ["u", "token", "offers", "availability", "eligible", "start", "power", "crowd"],
    )
    u = native["u"]
    assert t.equal(u, timescope(1) + 1)

    def panel(l, r):
        valid = (u > l) & (u <= r)
        offer = (native["offers"][valid, :, :, None] == subjects) & native[
            "availability"
        ][valid, :, :, None]
        same = (native["token"][valid, :, :, None] == subjects) & (
            native["eligible"][valid] & native["start"][valid]
        )[:, :, :, None]
        return t.stack([offer.any(2).sum((0, 1)), *same.sum((0, 1))], 1)

    periods = [
        (0, 29052),
        (19200, 19520),
        (19520, 19840),
        (19840, 20160),
        (22000, 22320),
        (22320, 22640),
    ]
    results = t.stack([panel(l, r) for l, r in periods])
    # Registration is relative to removed support. Keep each signed decision.
    publish(
        "influence",
        dict(
            day=days,
            pooled=pooled,
            above=ct,
            first=every,
            depth=compare,
            hit=hit,
            unique=unique,
            selection=v[focalpos],
            type=subjects,
        ),
        dict(
            day=d,
            n=support,
            first=first,
            range=t.stack([every.amin(0), every.amax(0)]),
            advance=(every < first[0]).sum(0),
            delay=(every > first[0]).sum(0),
            above=ct[indices, :, 1],
            at=pooled[indices, 0][:, [0, 1, 3, 5, 14, 15]],
            selected=pooled[indices, :, 14],
            qualified=hit[indices, v[focalpos[0]]],
            multiplicity=popularity[v[focalpos]],
            distinct=unique[indices],
            same=(subjects[0] == subjects[1]),
            dates=z.sum(0),
            opportunities=results,
            periods=periods,
            most=f.amax(1)[indices, 14],
            agree=(token[v] == subjects[0]).sum(),
        ),
    )
    # Is one input coordinate exceptional at B1 on the same dates? Keep aggregate channel labels only.
    x = t.cat([q["start"], q["otherStart"]], 3).double()
    layer = x[:, :, 1]
    value = layer - layer.mean(1, True)
    share = value.square() / value.square().sum(1, True)
    base = share[:, v[focalpos[0]]]
    panel_ratio = x.abs() / q["scale"]
    rel = panel_ratio[:, v[focalpos[0]], 1]
    pos = base[:, 0].argmax()
    time = t.where(base[:, 0] > 0.50)[0]
    publish(
        "exceptional",
        dict(day=days, share=base, relative=rel, points=time),
        dict(
            day=d,
            portion=base[indices],
            relative=rel[indices],
            at=days[pos],
            n=len(time),
            dates=days[time][:35],
            max=base.amax(0),
            ordinary=panel_ratio[indices, :, 1, 0].median(1).values,
        ),
    )
