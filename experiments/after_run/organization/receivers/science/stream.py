"""One chronological pass. Compute timing, exposure, sampling and controls together."""


def stream_index():
    global ledger, step_index
    steps = req.get("stream", [])
    ledger = arr("ledger", I).view(-1, 96, 9) if steps else None
    step_index = {k: i for i, k in enumerate(steps)}


def fixed_subset():
    # All held items plus 12 natural and 4 copy training items, fixed by index before outcomes.
    take = held_host.clone()
    for panel, n in [(ar(96) < 64, 12), (ar(96) >= 64, 4)]:
        take[t.where(panel & ~held_host)[0][:n]] = True
    return take


def join_scan():
    subset = fixed_subset()
    days = req["observations"]
    edges = []
    previous = None
    old = None
    when = None
    motifs = None
    stats = []
    starts = []
    power = []
    observed = []
    spans = []
    for k in days:
        if not len(observed) % 100:
            stepcheck()
        g = cleanobs(k)
        if k - 1 != when:
            previous = old = motifs = None
            spans.append(k)
        if previous is not None:
            assert k in step_index
            seq, path, cnt, loss, f, e = experience(k, g)
            signed = g("E").flatten(1)[:, ids]
            valid = cnt > 0
            assert valid.any()
            weights = cnt.double() / cnt.sum()
            prior, features, base, _, _ = previous
            dist0 = unit(f) @ unit(features).T
            align = dist0.max(1).values
            # Residual outside the ridge-smoothed span of fixed host profiles.
            q = unit(features)
            cov = q @ q.T
            z = t.linalg.solve(cov.double() + 0.001 * eye(len(q)), dist0.T.double()).T
            unexplained = 1 - (z * dist0).sum(1)
            usable = (path % 5 != 0) & valid
            held = (path % 5 == 0) & valid
            if motifs is not None:
                delta = unit(f) @ motifs.T
                gain = delta.abs().amax(1) - align
            else:
                gain = align * t.nan
            priority = unexplained * norm(e.double())
            pick = priority.masked_fill(~usable, -t.inf).topk(4).indices
            motifs = unit(f[pick]) if usable.sum() >= 4 else None
            # Rank bridge rows against a fixed discovery natural item for scratch, before destination use.
            scores = dist0[:, 0].double() * norm(e.double()) * weights
            if k - 1 in (9600, 14400):
                eligible0 = valid & (rowbank < 48)
                rank = scores.masked_fill(~eligible0, -t.inf).argsort(descending=True)
                removal = rank[:8]
                eligible0[removal] = False
                vals = loss.double().sum(1) / cnt.clamp_min(1)
                idx = t.where(eligible0)[0]
                control = []
                for a in removal:
                    d = (vals - vals[a]).abs().masked_fill(~eligible0, t.inf)
                    ref = d.argmin()
                    eligible0[ref] = False
                    control.append(ref)
                assert valid[removal].all() and len(idx) >= 8
                groups = stack(
                    [removal, stack(control), idx[perm(len(idx), rng(k))[:8]]]
                )
                report(
                    "rank" + str(k - 1),
                    dict(groups=groups, baseline=prior[0, 4], scores=scores, loss=vals),
                    "credit",
                    "entering W, active first-half groups fixed before post response",
                    [3, 5],
                    W=k - 1,
                    score=scores[groups].mean(1),
                    difficulty=vals[groups].mean(1),
                    sizes=[2, 4, 8],
                )
            lever = stack([norm(e), norm(signed), norm(f)])
            pos = ledger[step_index[k], :, 6]
            peak = g("arg").view(2, -1)[:, ids].long() & 131071
            winner = stack([t.bincount(v, minlength=98304).amax() for v in peak])
            risk = prior[:, 4]
            inc = unit(features.abs()) @ unit(e).T
            wrong = unit(features.roll(31, 1)) @ unit(f).T
            rowloss = loss.sum(1) / cnt.clamp_min(1)

            def align0(a, b):
                return (a.double() * b.double() * weights).sum(1)

            match = align0(dist0.T, inc)
            offset = (cnt * 128 + ((rowbank + 17) % 96)).argsort()[
                cnt.argsort(stable=True).argsort(stable=True)
            ]
            assert t.equal(cnt, cnt[offset])
            shuffled = align0(dist0.T, inc[:, offset])
            wrong0 = align0(wrong, inc)
            now = fixed_state(g)
            target = now[0][:, 4] - risk
            # Independent columns for history, exposure, wrong address and shuffled controls.
            lag = risk - old if old is not None else risk * t.nan
            edges.append(k)
            stats.append(
                stack([target, lag, match, shuffled, wrong0, base.double()])[
                    :, subset
                ].float()
            )
            starts.append(
                join2(
                    ((pos == 0) & valid).sum(),
                    valid.sum(),
                    cnt.sum(),
                    path.unique().numel(),
                    rowloss[valid].mean(),
                    (weights * rowloss).sum(),
                    align[valid].mean(),
                    unexplained[valid].mean(),
                    gain[held].nanmean(),
                    lever[0].amax(),
                    signed.double().mean(),
                    winner.sum(),
                )
            )
            power.append(optimizer(g))
            old = risk
        else:
            now = fixed_state(g)
        previous = now
        when = k
        observed.append(k)
        if len(observed) % 1200 == 0:
            publish(
                "progress" + str(k),
                dict(prefix=T(len(observed))),
                dict(
                    wave="credit",
                    edges=len(edges),
                    W=k,
                    outside=stack(starts)[-100:, 7].mean(),
                ),
            )
    values = stack(stats)
    a = stack(starts)
    assert len(edges) == len(step_index)
    key = mode[-1]
    report(
        "join" + key,
        dict(
            days=T(days, I),
            edges=T(edges, I),
            join=a.float(),
            series=values,
            telemetry=stack(power).float(),
        ),
        "credit",
        "fixed W to next entering rows and actual response",
        [3, 4, 5],
        states=len(days),
        edges=len(edges),
        spans=len(spans),
        mean=a.nanmean(0),
        q=quant(a),
        highExposure=quant(values[:, 2].mean(1)),
        movement=quant(stack(power)),
    )


def evaluate_joins():
    jobs0 = [loadpart("join" + str(i)) for i in range(7)]
    days = cat(j["days"] for j in jobs0)
    k = cat(j["edges"] for j in jobs0)
    assert (days.diff() > 0).all() and visible[days].all()
    assert t.equal(days[1:][days.diff() == 1], k)
    if len(days) == 25265:
        assert len(k) == 25164
    v = cat(j["series"] for j in jobs0).double().transpose(1, 2)
    temporal_windows(k, v)
    # Future exposure is a deliberately invalid predictor. Evaluate all on common support.
    future = v.roll(-1, 0)[:, :, 2]
    valid = (k.roll(-1) == k + 1) & (k.roll(1) == k - 1)
    train = (k <= 12600) & valid
    test = (k >= 16800) & valid
    scores = []
    subset = fixed_subset()
    holdout = held_host[subset]
    for target in [ar(96)[subset] < 64, ar(96)[subset] >= 64]:
        y = v[:, :, 0]
        columns = stack(
            [
                t.ones_like(y),
                v[:, :, 1],
                v[:, :, 5],
                v[:, :, 2],
                v[:, :, 3],
                v[:, :, 4],
                future,
            ]
        ).movedim(0, -1)
        calibration = train[:, None] & (~holdout & target)
        hold = test[:, None] & (holdout & target)
        obs = y[hold]
        rows = []
        for ix in [
            [],
            [0, 1, 2],
            [0, 1, 2, 3],
            [0, 1, 2, 4],
            [0, 1, 2, 5],
            [0, 1, 2, 6],
        ]:
            if ix:
                x = columns[calibration][:, ix]
                coef = t.linalg.solve(
                    x.T @ x + 1e-6 * eye(len(ix)), x.T @ y[calibration]
                )
                pred = columns[hold][:, ix] @ coef
            else:
                pred = obs * 0
            assert pred.isfinite().all()
            rows.append(
                join2(
                    T(len(obs)),
                    (pred - obs).abs().mean(),
                    (pred * obs < 0).sum(),
                    obs[pred * obs < 0].abs().sum(),
                    (obs.abs() > 0.001).sum(),
                )
            )
        scores.append(stack(rows))
    # Same outcomes at four resolutions, with real adjacency and gap censorship.
    calendar = {}
    for name, mask in calendars(k).items():
        selected = k[mask & (k != 29052)] if name == "public" else k[mask]
        calendar[name] = dict(n=len(selected), oneUpdate=(selected.diff() == 1).sum())
    film = loadpart("film22320")
    isolated = film["full"][:, :, 0]
    lag = film["full"][:, :, 5]

    def changes(x, floor):
        return (
            (x[1:] * x[:-1] < 0) & (x[1:].abs() > floor) & (x[:-1].abs() > floor)
        ).sum(0)

    report(
        "audit",
        dict(support=stack(scores)),
        "all",
        "shared chronology and closure denominators",
        [3, 4, 5],
        states=len(days),
        edges=len(k),
        calendar=calendar,
        models=stack(scores),
        addresses=eligible.sum(),
        exit=changes(isolated, 1e-7).sum(),
        utility=changes(lag, 0.001).sum(),
        planted=temporal(lag, 0.001),
        runs=[len(loadpart("run" + s)["visits"]) for s in ("14", "15")],
    )


def common_null(extra=None):
    # Same observed and randomized eligibility for each draw separately.
    outcomes = []
    details = []
    resolved = []
    dates0 = PARENTS if extra is None else [22320]
    for k in dates0:
        p = loadpart("credit" + str(k)) if extra is None else extra
        assert t.equal(p["address"], ids)
        results = []
        for b in range(16):
            keep = ids // 1536 == b
            a = p["changes"][keep].double()
            cur, local, carry, err = [a[..., i] for i in (2, 0, 1, 7)]
            realized = p["swaps"][keep, :, 3].double()
            gate = t.maximum(5 * err, 0.01 * rms0(local))
            ok = (
                p["support"][keep, None]
                & (local.abs() > gate)
                & (realized.abs() > gate)
                & (cur.abs() > gate)
            )
            resolved.append(
                stack(
                    [
                        ok.double().mean(0),
                        local.abs().mean(0),
                        realized.abs().mean(0),
                        (realized.abs() * ~ok).sum(0),
                        err.mean(0),
                    ]
                )
            )
            strata = 2 * (local > 0).long() + ok.long()
            for axis0 in [local.abs(), carry.abs(), gate]:
                strata = 3 * strata + axis0.argsort(0).argsort(0) * 3 // len(cur)
            r = t.rand((128, *local.shape), generator=rng(k + b), device=dev, dtype=F)
            ranks0 = strata.argsort(dim=0, stable=True).argsort(dim=0, stable=True)
            donor = (strata + r).argsort(1).gather(1, ranks0.expand_as(r))
            assert (strata[donor, ar(2)] == strata).all()
            alt = local + (cur - local)[donor, ar(2)]
            floor = t.maximum(gate, gate[donor, ar(2)])
            common = (
                ok
                & (alt.abs() > floor)
                & (local.abs() > floor)
                & (realized.abs() > floor)
                & (cur.abs() > floor)
            )
            focal = t.isin(ids[keep], T([24407, 5 * 1536 + 1319], I))
            peak = (
                realized.abs()
                .expand_as(alt)
                .masked_fill(~common | focal[:, None], -1)
                .argmax(1)
            )
            caps = [
                common,
                common & ~focal[:, None],
                common & ~focal[:, None] & (ar(len(local))[:, None] != peak[:, None]),
            ]
            for u in [24407, 5 * 1536 + 1319]:
                caps.append(common & (ids[keep, None] != u))

            def tally(value, mask):
                first = local * value < 0
                second = local * realized < 0
                c = first.long() * 2 + second.long()
                counts = [((c == i) & mask).sum(1) for i in range(4)]
                expected = div(
                    (counts[2] + counts[3]).double() * (counts[1] + counts[3]),
                    mask.sum(1),
                )
                return join2(
                    *counts,
                    expected,
                    (realized.abs() * (c == 3) * mask).sum(1),
                    ok.sum(0) - mask.sum(1),
                    mask.sum(1),
                )

            results.append(
                stack([stack([tally(cur, mask), tally(alt, mask)]) for mask in caps])
            )
        by = stack(results)
        details.append(by.nanmean(3))
        outcomes.append(by.nansum(0))
    all0 = stack(outcomes)
    report(
        "matched" if extra is None else "newnull22320",
        dict(
            draws=all0.float(),
            byBlock=stack(details).float(),
            resolution=stack(resolved),
            **(extra or {}),
        ),
        "timing",
        "paired per-draw common support",
        [3, 4, 5, 6],
        parents=dates0,
        means=all0.mean(3),
        contrast=quant((all0[:, :, 0] - all0[:, :, 1])[:, :, :, :, [3, 5]], 2),
        origin="P3"
        if extra is None
        else "new first-step population packet after two unchanged anchors",
    )


def temporal_windows(k, v):
    # Only complete 20-update windows. Compare a dense discrete path to what endpoints can see.
    c = t.where((k % 20 == 1) & (ar(len(k)) + 19 < len(k)))[0]
    c = c[k[c + 19] == k[c] + 19]
    if not len(c):
        publish(
            "absent",
            dict(n=T(0, I)),
            dict(wave="timing", reason="no connected windows"),
        )
        return
    panel = ar(96)[fixed_subset()] < 64
    delta = v[c[:, None] + ar(20), :, 0][:, :, panel]
    limit = 0.001
    path = nn.pad(delta.cumsum(1), (0, 0, 1, 0))
    net = path[:, -1]
    maxmove = path.abs().amax(1)
    quiet = delta.abs().amax((1, 2)) < limit
    random = perm(len(c), rng(719))[: min(len(c), 64)]
    first = (path.abs() > limit).long().argmax(1)
    both = (path.amax(1) > limit) & (path.amin(1) < -limit)
    misses = (maxmove > limit) & (net.abs() <= limit)
    # Paired distractor dates, signs, inserted quiet perturbations and sham measurements.
    visits = []
    for d in [0.0, 0.5, 1.0, 2.0, 4.0]:
        copy = path.clone()
        copy[:, 10] += d * limit * (1 - 2 * (ar(copy.shape[2]) % 2))
        t1 = copy[:, 10] - copy[:, 9]
        t2 = copy[:, 10] - copy[:, 11]
        detected = (t1 * t2 > 0) & (t1.abs() > limit) & (t2.abs() > limit)
        visits.append(
            stack(
                [
                    freq(detected),
                    freq(detected[quiet]) if quiet.any() else T(float("nan")),
                ]
            )
        )
    probes = stack(visits)
    challenge = {}
    # The sparse observer sees only visited values. Use a strong positive control (net change)
    # and a claim that may be wrong even when that control is exact (transient excursion).
    dates0 = k[c, None] - 1 + ar(21)
    for name, mask in calendars(dates0).items():
        if name == "public":
            mask &= dates0 != 29052
        bothEnds = mask[:, 0] & mask[:, -1]
        visiblePeak = path.abs().masked_fill(~mask[:, :, None], 0).amax(1)
        omit = (visiblePeak <= limit) & (maxmove > limit) & bothEnds[:, None]
        right = ((visiblePeak > limit) == (maxmove > limit)) & bothEnds[:, None]
        early = path.abs().masked_fill(~mask[:, :, None], 0) > limit
        when = early.long().argmax(1)
        detected = early.any(1) & bothEnds[:, None]
        challenge[name] = dict(
            windows=bothEnds.sum(),
            abstain=(~bothEnds).sum() * net.size(1),
            peakCorrect=right.sum(),
            peakMissed=omit.sum(),
            missedMass=maxmove[omit].sum(),
            missedTiming=((when != first) & detected).sum(),
            timed=detected.sum(),
            netCorrect=bothEnds.sum() * net.size(1),
        )
    report(
        "clocks",
        dict(
            entering=k[c] - 1,
            net=net.float(),
            peak=maxmove.float(),
            both=both,
            first=first.int(),
            random=random,
            quiet=quiet,
        ),
        "timing",
        "B7 natural deletion changes at the identical fixed sites",
        [3, 5],
        windows=len(c),
        gridComparison=challenge,
        sites=net.shape[1],
        endMiss=misses.sum(),
        mass=maxmove[misses].sum(),
        both=both.sum(),
        netResolved=(net.abs() > limit).sum(),
        randomMiss=misses[random].sum(),
        randomN=len(random),
        quiet=quiet.sum(),
        shamAndDose=probes,
        detection=(probes[-1] >= 0.8) & (probes[0] <= 0.05),
    )
