def calibration():
    # Known-rank error and rank-null. Identical margins can arise from a common temperature.
    x = ((ar(8)[:, None] >> ar(3)) & 1).double()
    target = 2 * x - 1
    values = []
    for rank in (1, 2, 3):
        u = eye(3)[:, :rank]
        if rank < 3:
            u[rank:, 0] = -0.65
        out = target @ u @ u.T
        pred = out[3] + out[5] + out[6] - out[1] - out[2] - out[4] + out[0]
        values.append(
            stack(
                [pred, out[7], out[7] + (target[7] - pred), target[7], out[7].roll(1)]
            )
        )
        close(pred, out[7])
    report(
        "knownrank",
        dict(out=stack(values)),
        "reachability",
        "constructed rank controls only",
        [1, 2, 5],
        rank=[1, 2, 3],
        test=stack(values),
    )


def run_campaign_job():
    frame()
    stream_index()
    if "assettok" in inputs:
        get_assets()
    if mode == "pilot":
        publish(
            "prediction",
            dict(stamp=T(time.time())),
            dict(wave="transfer", hash=FORECAST_HASH, utc=time.time(), seeds=[14, 15]),
        )
        common_null()
        calibration()
        bank = mine()
        power = []
        for k in [29052, 3800, 0]:
            if k not in req["dates"]:
                continue
            start = clock()
            w = model(matrices(k))
            error = parity(w)
            data, summary = profile(w, k, 8, True, True, pilot=True)
            preliminary = article_visit(k, w, pilot=True)
            x, o, q = cube(bank, 8)
            # Disposable qualification on singles/pairs only.
            y, z, h, end = cube_cache(w, x[:, :, :7], q, 7)
            metrics = cube_metric(w, end, o)
            assert metrics.isfinite().all()
            data = preliminary["p2b0u0contrasts"]
            bootstrap = (data - data.mean(0))[
                t.randint(len(data), (1024, 128), device=dev, generator=rng(234))
            ].mean(1)
            passrate = freq(
                (bootstrap + 0.04 - 4.6 * data.std(0) / 128**0.5 > 0.02).all(1)
            )
            power.append(passrate)
            report(
                "verify" + str(k),
                dict(test=metrics.float()),
                "all",
                "pilot only",
                [1, 2, 3, 4, 5],
                W=k,
                error=error,
                power=passrate,
                seconds=clock() - start,
                peak=t.cuda.max_memory_reserved(),
            )
        assert len(power) == 3
        report(
            "power",
            dict(power=stack(power)),
            "recipient",
            "disposable calibration",
            [3, 5],
            power=stack(power),
            individual=False,
        )
    elif mode == "peaks":
        historical_peaks()
    elif mode in ("receivers", "challenge"):
        cache = {}
        out = []
        days = []
        refGroup = T([], I)
        for k in req["dates"]:
            w = model(matrices(k))
            deep = k in AGES or mode == "challenge"
            data, summary = profile(
                w, k, 16 if small_run else 32, deep, deep, challenge=mode == "challenge"
            )
            if mode == "receivers":
                if k == 29052:
                    refGroup = data["groups"]
                if k in GRID["receivers"]:
                    cache[k] = w
                if k in PUBLIC:
                    out.append(data["census"])
                    days.append(k)
            report(
                "receiver" + str(k),
                data,
                "recipient",
                "presampled families, low energy and target groups",
                [1, 3, 4, 5],
                choice=req["choice"],
                **summary,
            )
        if mode == "receivers":
            swap_ages(cache)
            report(
                "reference",
                dict(
                    days=T(days, I),
                    census=stack(out) if out else T([]),
                    frozen=refGroup,
                ),
                "transfer",
                "exact common dates only",
                [3, 5],
                W=days,
            )
    elif mode == "article":
        power = loadpart("power")["power"]
        anchor = {}
        for k in req["dates"]:
            w = model(matrices(k))
            article0 = article_visit(k, w)
            if k == 3800:
                anchor = article0
            if k == 29052 and anchor:
                comparisons = []
                for p in (0, 1):
                    a = f"p{p}b0u0"
                    valid = anchor[a + "eligible"] & article0[a + "eligible"]
                    v = (
                        article0[a + "contrasts"][valid]
                        - anchor[a + "contrasts"][valid]
                    )
                    comparisons.append(stats_ci(v))
                report(
                    "articleDelta",
                    dict(power=power),
                    "recipient",
                    "same lexical families at W3800 and W29052",
                    [1, 3, 4, 5],
                    paired=comparisons,
                    calibration=power,
                    individual=False,
                )
            transplants(w, k)
            url = url_test(w, k)
            report(
                "url" + str(k),
                dict(day=T(k, I)),
                "recipient",
                "M006 selection control",
                [1, 3, 5],
                W=k,
                **url,
            )
    elif mode == "triples":
        bank = loadpart("lexicon")
        for k in req["dates"]:
            prospective(k, matrices(k), bank)
    elif mode == "context":
        readers = []
        for k in req["dates"]:
            w = model(matrices(k))
            histories(w, k, loadpart("lexicon"))
            grammar_visit(w, k, readers)
        if readers:
            decoding(readers)
    elif mode == "factors":
        previous = None
        for k in req["dates"]:
            w = model(matrices(k))
            previous = geometry_panel(w, k, previous)
            if k in (9600, 14400, 19620, 22320, 29052):
                residual_controls(w, k)
                binding_probe(w, k)
                form_controls(w, k)
    elif mode.startswith("seed"):
        seeds(int(mode[-2:]))
    elif mode.startswith("scan"):
        join_scan()
    elif mode in REPLAYS:
        if req["segments"]:
            paired_replay()
        else:
            publish(
                "omitted",
                dict(n=T(0, I)),
                dict(wave="timing", reason="formation excluded at smaller ceiling"),
            )
    elif mode == "reach":
        for k in req["dates"]:
            w = model(matrices(k))
            for b in (1, 5, 7, 15):
                roots_panel(w, k, b)
    elif mode == "audit":
        evaluate_joins()
    else:
        raise RuntimeError(mode)
