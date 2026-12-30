"""M022 extension. Clean residual panel only. Does not evaluate any treatments."""


def original_panel():
    import ast

    a = zlib.decompress(base64.b64decode(req["m22"]))
    assert sha(req["m22"].encode()) == "2242abf61490a206aa3396824cd87fe5650fa08ef4fa69568b2ac0dfa3bdbe7b"
    assert a[:6] == b"\x93NUMPY"
    j = 10 if a[6] == 1 else 12
    n = int.from_bytes(a[8:j], "little")
    h = ast.literal_eval(a[j : j + n].decode())
    assert not h["fortran_order"]
    dtype = {"<i4": t.int32, "<i8": I, "<u2": t.int16}[h["descr"]]
    x = t.frombuffer(bytearray(a[j + n :]), dtype=dtype).cuda().view(h["shape"])[:128, :64].long()
    if dtype == t.int16:
        x = x & 65535
    assert x.shape == (128, 64) and ((x >= 0) & (x < 50280)).all()
    code = raw("m22block")
    assert sha(code) == "06e8121a84d920454efadf439c3565dfee4b3cd472c9c1bc3a00678fe33dc138"
    module = {}
    exec(compile(code.split(b"def teacher(")[0], "original-M022-block", "exec"), module)
    return x, module["block"]


def m22_optimizer(k, m, axis):
    # [3,16,384] channel statistics, ordering up, gate, writer. The latter
    # measures the output dimension. No assumption of equal input and output.
    if len(m) != 297 or k - 1 not in visible:
        return t.full((3, 16, 384, 4), t.nan, device=dev)
    a = vectors(m, "m1").double()
    v = vectors(m, "m2").double()
    get, _, _ = checked(k, fetch(k))
    for name, vec in (("moment1", a), ("moment2", v)):
        assert t.allclose(
            get(name).reshape(3, U)[:, ids], vec.norm(dim=-1).float(), rtol=2e-6, atol=1e-30
        )
    ideal = a / ((v / (1 - 0.95**k)).sqrt() + 1e-8)

    def share(z):
        return div(z, z.sum(-1, keepdim=True))

    def group(z):
        sums = t.zeros((3, 16, 384), device=dev, dtype=F)
        sums.index_add_(1, blocks, z)
        return sums / eligible.sum(1)[:, None]

    stats = t.stack(
        [
            group(share(v)),
            group(nn.one_hot(v.argmax(2), 384).double()),
            group(share(a.square())),
            group(share(ideal.square())),
        ],
        -1,
    )
    assert (stats.sum(2) - 1).abs().max() < 1e-7
    return stats.float()


def m22_sync(k, m, axis):
    # All first half-wide maxima on real examples actually seen by Wk.
    # Busiest site per block and half, plus exact synchronous contributions.
    if k + 1 not in visible:
        return t.full((16, 2, 16), t.nan, device=dev)
    b = fetch(k + 1)
    get, _, info = checked(k + 1, b)
    assert info is not None
    loc0 = wire["update"]["arg"]["offset"]
    arg = t.frombuffer(b, dtype=t.int32, offset=loc0, count=2 * U).cuda().view(2, U)[:, ids].long()
    amp = get("legacy")[:147456].view(2, 16, 3, 1536)[:, :, 1].reshape(2, U)[:, ids]
    power = get("A2").reshape(2, U)[:, ids]
    loc = arg & 131071
    assert (loc < 98304).all() and (arg >> 17 <= 1).all()
    offset = ar(32).reshape(2, 16)[:, blocks] * 98304
    counts = t.bincount((loc + offset).flatten(), minlength=32 * 98304).reshape(2, 16, 98304)
    n, site = counts.max(2)
    hit = loc == site[:, blocks]
    start = loc % 2048 == 0
    wrote = vectors(m)[2][:, axis[:3]]
    signed = amp * (1 - 2 * (arg >> 17))

    def pool(z):
        return layered(z).sum(2)

    def writes(take):
        return t.stack([pool(signed * take * w) for w in wrote.T], 2)

    pop = eligible.sum(1)
    # Reported synchronous write is a partial sum of the eligible maxima
    # at this site. Other neurons' products there are not recorded.
    feats = t.stack(
        [
            n,
            site % 2048,
            n / pop,
            pool(start) / pop,
            pool(hit * power) / pool(power),
            pool(start * power) / pool(power),
            pool(hit * amp.square()) / (98304 * pool(power)),
            pool(start * amp.square()) / (98304 * pool(power)),
            pool(hit & (arg >> 17 == 1)) / n,
            site // 2048,
        ],
        2,
    )
    return t.cat([feats, writes(hit), writes(start)], 2).transpose(0, 1).float()


def m22_measure(k, m, hosts, block, axis):
    w0 = {
        key.removeprefix("model/transformer."): value
        for key, value in m.items()
        if key.startswith("model/")
    }
    assert len(w0) == 99
    x = w0["wte.weight"][hosts]
    outputs = []
    details = []
    leaders = []
    for i in range(16):
        old = x
        x, prod, mid, *_ = block(w0, i, x, record=True)
        outputs.append(x)
        # Block i FF input and the separate attention and FF writes at p0.
        scale = w0[f"blocks.{i}.ff_norm.weight"]
        vec = mid * t.rsqrt(mid.square().mean(-1, keepdim=True) + 1e-6) * scale
        at = mid[:, 0] - old[:, 0]
        ff = x[:, 0] - mid[:, 0]
        mag = vec.square()
        exposure = mag / mag.sum(-1, keepdim=True)
        # Compare isolated high exposures with ordinary positions.
        details.append(
            t.stack(
                [
                    mid[:, 0].abs().median(0).values,
                    at.median(0).values,
                    ff.median(0).values,
                    exposure[:, 0].mean(0),
                    exposure[:, 1:].mean((0, 1)),
                    scale.abs(),
                    mid[:, 0].abs().median(0).values / mid.abs().flatten(1).median(1).values.median(),
                    (mid[:, 0].abs() / mid.abs().flatten(1).median(1).values[:, None]).median(0).values,
                ],
                1,
            )
        )
        # On the fixed panel, directly measure MLP contributions of eligible
        # writers at starts, separately from training top-site partial sums.
        members0 = ids[members[i]] % 1536
        products = prod[:, 0, members0]
        y = products[:, None] * w0[f"blocks.{i}.ff_out.weight"][axis[:3]][:, members0]
        mean = y.mean(0)
        lead = mean.abs().argmax(1)
        leaders.append(
            t.stack(
                [
                    members0[lead],
                    mean[ar(3), lead],
                    mean.sum(1),
                    mean.abs().sum(1),
                    ff[:, axis[:3]].mean(0),
                    (prod[:, :, members0].abs().argmax(1) == 0).float().mean().expand(3),
                ],
                1,
            )
        )
    z = t.stack(outputs, 1)
    med = z.abs().flatten(2).median(-1).values
    ratio = z[:, :, 0].abs() / med[:, :, None]
    raw0 = z[:, :, 0]
    peak = z.abs().argmax(2) == 0
    rare = (z.abs() > 100 * med[..., None, None]).any(-1).sum(2) <= 3
    a = raw0[:, :, axis[:3]]
    stable = (
        (a[:, :, 1:] / a[:, :, :1] / T([-0.48577985167503357, 0.32961806654930115], t.float32) - 1).abs()
        < 0.2
    ).all(-1)
    threshold = a.abs() > 100 * med[:, :, None]
    loc = peak[:, :, axis[:3]]
    trans = a.abs() > a[:, [0, 15]].abs().amax(1, True)
    alone = (threshold & loc & trans)[:, 6:14].all(1)
    joint = (threshold & loc & trans).all(2)
    count = (joint & stable & rare)[:, 6:14].all(1).sum()
    prior = req["counts"].get(str(k))
    if prior is not None:
        assert count == prior, ("M022", k, int(count), prior)
    features = t.stack(
        [
            raw0.abs().median(0).values,
            ratio.median(0).values,
            raw0.median(0).values,
            (ratio > 100).float().mean(0),
            peak.float().mean(0),
            z[:, :, 1:].abs().median(2).values.median(0).values,
            (ratio > 10).float().mean(0),
            (ratio > 30).float().mean(0),
        ],
        -1,
    )
    broad = t.cat([features, t.stack(details)], -1)
    assert broad.isfinite().all()
    events = t.cat(
        [
            alone.sum(0),
            threshold[:, 6:14].all(1).sum(0),
            t.stack([count, joint[:, 6:14].all(1).sum(), T(int(prior is not None), I)]),
        ]
    )
    opt = m22_optimizer(k, m, axis)
    sync0 = m22_sync(k, m, axis)
    return dict(
        day=T(k, I),
        res=broad[:, axis],
        joint=events,
        lead=t.stack(leaders),
        opt=opt[:, :, axis],
        sync=sync0,
        denom=med.median(0).values,
        opt_rank=(opt[:, :, :, None, 0] > opt[:, :, None, axis, 0]).sum(2).int() + 1,
        res_rank=(broad[:, :, None, 1] > broad[:, None, axis, 1]).sum(1).int() + 1,
        all_res=broad[:, :, [0, 1, 3, 11, 12, 13, 15]],
        all_opt=opt[:, :, :, :2],
        spread=t.quantile(ratio[:, :, axis[:3]], T([0.1, 0.9], t.float32), 0),
    )


def spikegrid():
    hosts, block = original_panel()
    axis = T([315, 343, 270, 14, 367], I)
    pilot = req["mode"] == "spikepilot"
    for lo, hi in req["segments"]:
        series = []
        for k in range(lo, hi):
            if "snap" + str(k) not in inputs:
                continue
            assert k in visible
            row = m22_measure(k, matrices(k), hosts, block, axis)
            if not row["opt"].isfinite().all():
                for name in ("all_res", "all_opt"):
                    row.pop(name)
            series.append(row)
        if not series:
            publish("h" + str(lo), dict(day=ar(0)), dict(n=0))
            continue
        dense = [r for r in series if "all_opt" in r]
        table = stackmap([{a: b for a, b in r.items() if not a.startswith("all_")} for r in series])
        if dense:
            for name in ("all_res", "all_opt"):
                table[name] = t.stack([r[name] for r in dense])
        r = series[-1]
        d = dense[-1] if dense else r
        summary = dict(
            n=len(series),
            last=r["day"],
            joint=r["joint"],
            median9=r["res"][9, :3, 1],
            raw9=r["res"][9, :3, 0],
            exposure1=r["res"][1, :3, 11:13],
            full=[z["day"] for z in dense],
            v1=d["opt"][:2, 1, :3, :2],
            v9=d["opt"][:2, 9, :3, :2],
            sync1=r["sync"][1, :, :4],
            lead1=r["lead"][1],
        )
        publish(("test" if pilot else "h") + str(lo), table, summary)


def spikeread():
    # Reconcile support independently of the acquisition segmentation.
    packets = [loadpart("h" + str(lo)) for lo in range(0, N, 480)]
    y = {key: t.cat([v[key] for v in packets if key in v]) for key in packets[0]}
    for key in ("all_res", "all_opt"):
        y[key] = t.cat([v[key] for v in packets if key in v])
    day = y["day"]
    assert len(day) == 1248 and t.equal(
        day, T([i for i, o in enumerate(doc("provenance")) if o is not None and o[3] is not None], I)
    )
    assert y["joint"][:, -1].sum() == 64 and y["joint"][-1, 6] == 127
    support = y["opt"][:, 0, 0, 0, 0].isfinite()
    assert support.sum() == len(y["all_opt"])
    if req["mode"] == "link":
        return channel_link(y, support)
    publish(
        "spikeclock",
        dict(day=day, support=support),
        dict(n=len(day), verified=y["joint"][:, -1].sum(), full=support.sum()),
    )

    panel_clocks(y, support)
    panel_anchors(y, support)
    panel_synchrony(y, support)
    channel_exceptions(y, support)
    channel_clocks(y, support)
    panel_export(y, support)


def history(d, events):
    # Inclusive crossing, consecutive positive visits, and subsequent reversals.
    # The markers carry the previous actual observation including across gaps.
    shape = (len(d),) + (1,) * (events.ndim - 1)
    calendar = d.view(shape).expand_as(events)
    before = t.cat([T([-1], I), d[:-1]]).view(shape).expand_as(events)
    first = calendar.masked_fill(~events, N).amin(0)
    consistent = t.zeros_like(events)
    consistent[:-2] = events[:-2] & events[1:-1] & events[2:]
    three = calendar.masked_fill(~consistent, N).amin(0)
    prev = before.masked_fill(calendar != first, -1).amax(0)
    return t.stack(
        [
            prev,
            first.masked_fill(first == N, -1),
            three.masked_fill(three == N, -1),
            events.sum(0),
            (events[:-1] & ~events[1:]).sum(0),
            events[-1].long(),
        ],
        -1,
    )


def panel_clocks(y, support):
    d = y["day"]
    r = y["res"][:, :, :3]
    v = y["opt"][support, :, :, :3]
    f = d[support]
    crossings = []
    for m in [r[..., 6], r[..., 7], r[..., 3], r[..., 15] / 200.0]:
        crossings.append(history(d, m > 0.5))
    for m in [v[..., 0] > 10 / 384, v[..., 0] > 0.05, v[..., 1] > 0.5]:
        for i in range(3):
            crossings.append(history(f, m[:, i]))
    clocks = t.stack(crossings)
    complete = history(d, y["joint"][:, :8] > 64)
    peak = r[..., 0].argmax(0)
    stats = t.stack(
        [
            d[peak],
            r[..., 0].amax(0),
            r[-1, ..., 0],
            r[-1, ..., 1],
            r[-1, ..., 5],
            r[-1, ..., 11],
            r[-1, ..., 12],
            r[-1, ..., 13],
        ],
        -1,
    )
    optmax = t.stack(
        [
            f[v[..., 0].argmax(0)],
            v[..., 0].amax(0),
            v[-1, ..., 0],
            v[-1, ..., 1],
            v[-1, ..., 2],
            v[-1, ..., 3],
        ],
        -1,
    )
    # Decompose the longest-lived zero in the all-layer rule by the
    # smallest fraction of hosts above 100x in the eight required layers.
    limits = []
    for c in range(3):
        i = t.where(y["joint"][:, c] > 64)[0]
        if not len(i):
            continue
        q = ar(len(d))[(d >= d[i[0]] - 500) & (d <= d[i[0]] + 240)]
        weakest = r[q, 6:14, c, 3]
        limits.append(
            dict(
                c=c,
                days=d[q],
                passed=y["joint"][q, c],
                over=y["joint"][q, 3 + c],
                layer=6 + weakest.argmin(1),
                count=weakest.amin(1) * 128,
            )
        )
    publish(
        "timing",
        dict(screen=clocks, channel=complete, stats=stats, peak=optmax),
        dict(
            joint=complete,
            limits=limits,
            block1=clocks[:, 1],
            block9=clocks[:, 9],
            first=clocks[..., 1],
            third=clocks[..., 2],
            raw=stats,
            moment=optmax,
        ),
    )
    # Same-clock comparison at matched restarts, including a search for
    # coordinates with one kind of outlier status and not the other.
    all_r = y["all_res"]
    all_v = y["all_opt"]
    assert t.equal(all_r[:, :, [315, 343, 270], 1], r[support, :, :, 1])
    assert t.equal(all_v[:, :, :, [315, 343, 270], 0], v[:, :, :, :, 0])
    p = all_v[:, :2, ..., 0].mean(1)
    z = all_r[..., 2] > 0.5
    strong = p > 10 / 384
    overlap = t.stack([z.sum(-1), strong.sum(-1), (z & strong).sum(-1)], 2)
    right = t.tensor([315, 343, 270], device=dev)
    summaries = []
    for i in (0, 1, 2, 3, 5, 6, 9, 12, 13, 14, 15):
        rank = p[-1, i].argsort(descending=True)
        amp = all_r[-1, i, :, 1].argsort(descending=True)
        summaries.append(
            dict(
                block=i,
                optimizer=rank[:6],
                response=amp[:6],
                mass=p[-1, i, rank[:6]],
                ratio=all_r[-1, i, rank[:6], 1],
                trio=all_r[-1, i, right, :],
                ranks=(p[-1, i, None] > p[-1, i, right, None]).sum(1) + 1,
            )
        )
    publish(
        "intersection",
        dict(days=f, counts=overlap),
        dict(
            full=len(f),
            total=overlap.sum((0, 1)),
            by_layer=overlap.sum(0),
            terminal=overlap[-1],
            examples=summaries,
        ),
    )


def panel_anchors(y, support):
    d = y["day"]
    for day in [0, 240, 720, 1440, 2880, 4800, 9600, 14400, 19200, 24840, 29052]:
        if not (d == day).any():
            continue
        q = t.where(d == day)[0][0]
        r = y["res"][q, :, :3]
        opt = y["opt"][q, :, :, :3]
        z = y["sync"][q]
        publish(
            "anchor" + str(day),
            dict(day=q),
            dict(
                day=d[q],
                full=support[q],
                joint=y["joint"][q],
                raw=r[..., 0],
                ratio=r[..., 1],
                signed=r[..., 2],
                ordinary=r[..., 5],
                spread=y["spread"][q],
                mid=r[..., 15],
                start=r[..., 11],
                bulk=r[..., 12],
                gain=r[..., 13],
                denom=y["denom"][q],
                attention=r[..., 9],
                ff=r[..., 10],
                leaders=y["lead"][q],
                v=opt[..., 0],
                mode=opt[..., 1],
                rank=y["opt_rank"][q, :, :, :3],
                m1=opt[..., 2],
                update=opt[..., 3],
                sync=z[:, :, :10],
                partial=z[:, :, 10:],
            ),
        )


def panel_synchrony(y, support):
    d = y["day"]
    x = y["sync"].double()
    valid = x[:, 0, 0, 0].isfinite()
    assert t.equal(valid, (d < N - 1) & ok[(d + 1).clamp_max(N - 1)])
    mean = x.mean(2)
    crowd = mean[:, :, 2]
    pos = mean[:, :, 3]
    res = y["res"][:, :, :3].double()
    # Difference across adjacent saves only when the entire intervening
    # state path is open. Count each update once, with both halves.
    use = valid[:-1] & valid[1:] & (d[1:] - d[:-1] == 20)
    use &= ok[(d[:-1, None] + ar(22)).clamp_max(N - 1)].all(1)

    def delta(u):
        return (u[1:] - u[:-1])[use]

    curves = t.stack([res[..., 1].log1p(), res[..., 11], res[..., 12], res[..., 0].log1p()], 3)

    def compare(a, b):
        return corr(a, b, dim=0)

    reports = []
    for a, b in [(1, 480), (480, 1440), (1440, 3360), (3360, 9600), (9600, 19369), (19369, N)]:
        keep = (d >= a) & (d < b) & valid
        at = support & keep
        z = mean[keep]
        reports.append(
            dict(
                start=a,
                n=keep.sum(),
                full=at.sum(),
                share=z[:, 1:, :].mean(0),
                power=y["opt"][at, :2, :, :3, 0].mean((0, 1)),
                correlation=compare(crowd[keep, :, None, None], curves[keep]),
                actual_start=pos[keep].mean(0),
                busiest_start=(x[keep, :, :, 1] == 0).double().mean((0, 2)),
                fixed=y["lead"][keep, :, 0, 5].mean(0),
            )
        )
    dv = delta(curves)
    summary = []
    for outcome in [crowd, pos]:
        dz = delta(outcome)[:, :, None, None]
        # Wrong-clock and adjacent-layer controls are sensitivity checks.
        summary.append(
            dict(
                level=compare(outcome[valid, :, None, None], curves[valid]),
                change=compare(dz, dv),
                shifted=compare(dz.roll(11, 0), dv),
                neighbor=compare(dz, dv.roll(1, 1)),
            )
        )
    publish(
        "synchrony",
        dict(day=d[valid], pair=d[:-1][use], level=crowd[valid].float(), position=pos[valid].float()),
        dict(n=valid.sum(), n_diff=use.sum(), periods=reports, trials=summary),
    )
    # Test the competition between a typical training-input explanation
    # and outlier-driven concentration over ALL coordinates in the layer.
    r = y["all_res"].double()
    v = y["all_opt"].double()[:, :2, ..., 0].mean(1)
    ranks = []
    for i in [1, 3, 4, 5, 6]:
        a = r[..., i]
        ca = cos(a, v)
        leading = a.argmax(2) == v.argmax(2)
        ranks.append(
            dict(
                cos=ca.mean(0),
                hit=leading.sum(0),
                drop315=cos(a[:, :, ar(384) != 315], v[:, :, ar(384) != 315]).mean(0),
            )
        )
    writes = y["lead"][:, :, :3]
    total = writes[..., 4].double().mean(0)
    aggregate = []
    for a, b in [(0, 2400), (2400, 9600), (9600, 19369), (19369, N)]:
        q = writes[(d >= a) & (d < b)]
        wins = q[..., 0].long()
        m = t.mode(wins, dim=0).values
        aggregate.append(
            dict(
                n=len(q),
                start=a,
                mode=m,
                votes=(wins == m).sum(0),
                direct=q[..., 1].mean(0),
                net=q[..., 4].mean(0),
                nonzero=(q[..., 0] == 1367).sum(0),
                middle=(q[..., 0] == 1319).sum(0),
            )
        )
    publish("writers", dict(net=total), dict(n=len(v), profiles=ranks, leaders=aggregate))


def panel_export(y, support):
    # Printable numeric data and pre-positioned figure marks, no raw host rows.
    d = y["day"]
    r = y["res"][:, :, :3].double()
    q = y["opt"][:, :, :, :3].double()
    sync = y["sync"].double().mean(2)

    def repeat(v):
        return v[:, :, None].expand(-1, -1, 3)

    rows = t.stack(
        [
            d[:, None, None].expand_as(r[..., 0]),
            ar(16)[None, :, None].expand_as(r[..., 0]),
            T([315, 343, 270])[None, None].expand_as(r[..., 0]),
            *r[..., [0, 1, 2, 3, 4, 5, 11, 12, 15]].unbind(-1),
            repeat(y["denom"]),
            *q[..., 0].unbind(1),
            *q[..., 1].unbind(1),
            repeat(sync[..., 2]),
            repeat(sync[..., 3]),
            y["lead"][..., 0],
            y["lead"][..., 1],
            y["lead"][..., 4],
            r[..., 9],
        ],
        -1,
    )
    # Relative scales are logarithmic for amplitudes, linear for fractions.
    projected = t.stack(
        [
            r[..., 0].log1p() / math.log(10001),
            r[..., 1].log1p() / math.log(1001),
            q[:, 0, ..., 0],
            q[:, 1, ..., 0],
            q[:, 2, ..., 0],
            r[..., 11],
            r[..., 12],
            repeat(sync[..., 2]),
            repeat(sync[..., 3]),
        ],
        -1,
    )
    x = (d.double() * 900 / 29052 * 10).round().long()
    y0 = (1900 * (1 - projected.clamp(0, 1))).round().long()
    y0[~projected.isfinite()] = -1
    for j in range(0, len(d), 8):
        s = slice(j, j + 8)
        chunk = rows[s]
        publish(
            "trace" + str(j),
            dict(day=d[s]),
            dict(x=x[s], days=d[s], joint=y["joint"][s], y=y0[s], rows=(chunk * 1e7).round() / 1e7),
        )


def channel_exceptions(y, support):
    v = y["all_opt"]
    d = y["day"][support]
    summary = []
    for i in (0, 1, 5, 9, 15):
        s = v[:, :, i, :, :].double()
        top = s[:, 0, :, 1].topk(3)
        output = []
        # Mode share, competing coordinates, coincident extremum fraction,
        # nearby restarts and very low share among otherwise saturated saves.
        extreme = s[:, 0, 315, 1]
        keep = ((d >= 7200) & (d <= 8400)) | ((d > 2400) & (extreme < 0.95) & (i == 1)) | (d == 29052)
        x = y["sync"][support, i].double()
        syn = x.nanmean(1)[:, [0, 2, 3, 4, 6]]
        for ix in t.where(keep)[0]:
            output.append(
                dict(
                    day=d[ix],
                    competitors=top.indices[ix],
                    fractions=top.values[ix],
                    mass=s[ix, 0, 315, 0],
                    input=y["all_res"][ix, i, 315, 3:5],
                    next=syn[ix],
                )
            )
        # Distinguish a short shock in concentration from the stage-level trend.
        adjacent = (d[1:] - d[:-1] == 240) & ok[(d[:-1, None] + ar(241)).clamp_max(N - 1)].all(1)
        stats = []
        for z in [s[:, 0, 315, 0], extreme, y["all_res"][:, i, 315, 1].double()]:
            dz = z.diff()[adjacent]
            da = syn.diff(dim=0)[adjacent]
            use = da.isfinite().all(1) & dz.isfinite()
            stats.append(
                dict(
                    n=use.sum(),
                    difference=corr(dz[use, None], da[use]),
                    comparison=corr(dz[use, None], da[use].roll(3, 0)),
                )
            )
        summary.append(dict(block=i, examples=output, trend=stats))
    publish("channelcases", dict(day=d), dict(summary=summary))


def channel_clocks(y, support):
    d = y["day"]
    j = y["joint"]
    s = d[support]
    v = y["opt"][support, :, :, :3, ...].double()
    r = y["res"][:, :, :3].double()
    assert (j[:, 6] <= j[:, :3].amin(1)).all()
    refs = []
    for c in range(3):
        at = t.where(j[:, c] > 64)[0][0]
        z = t.where(r[:, 9, c, 3] > 0.5)[0][0]
        lo = r[at, 6:14, c, 3].argmin() + 6
        t0 = t.where(d == 14400)[0][0]
        k = t.stack([z, t0, at, T(len(d) - 1, I)])
        refs.append(
            dict(
                c=c,
                bottleneck=lo,
                day=d[k],
                raw=r[k, lo, c, 0],
                median=y["denom"][k, lo],
                ratio=r[k, lo, c, 1],
                counts=r[k, 6:14, c, 3] * 128,
                ordinary=r[k, lo, c, 5],
                gain=r[k, lo, c, 13],
                start=r[k, lo, c, 11],
                bulk=r[k, lo, c, 12],
            )
        )
    above = v[..., 0] > 10 / 384
    strong = v[..., 0] > 0.05
    majority = v[..., 1] > 0.5
    tally = []
    for a in [above, strong, majority]:
        count = a.sum(0)
        tally.append(
            dict(
                visits=count,
                across=(count > 0).sum(1),
                maxima=count.amax(1),
                early=a[s < 2400].sum((0, 2)),
                late=a[s >= 19369].sum((0, 2)),
            )
        )
    # Compare shared first-layer influence with position-selective downstream writes.
    detail = []
    for i in [1, 5, 6, 9, 13, 14, 15]:
        a = y["lead"][:, i]
        for u in [1319, 1367] if i in (5, 15) else []:
            mask0 = a[..., 0] == u
            late = d >= 19369
            detail.append(
                dict(
                    block=i,
                    unit=u,
                    first=history(d, mask0),
                    late=mask0[late].sum(0),
                    total=late.sum(),
                    shared=mask0.all(1).sum(),
                    joint=(mask0.all(1) & late).sum(),
                )
            )
    publish(
        "limiting",
        dict(calendar=d),
        dict(
            full=s,
            controls=refs,
            tally=tally,
            first=history(d, j[:, :8] > 0),
            late=detail,
            c270_equal=(j[:, 6] == j[:, 2]).sum(),
            positive=(j[:, 2] > 0).sum(),
            positive_equal=((j[:, 6] == j[:, 2]) & (j[:, 2] > 0)).sum(),
        ),
    )


def channel_link(y, support):
    d = y["day"]
    f = d[support]
    axis = T([315, 343, 270], I)
    other = ~t.isin(ar(384), axis)
    r = y["all_res"].double()
    v = y["all_opt"].double()
    start, regular = r[..., 3], r[..., 4]
    assert (regular.sum(-1) - 1).abs().max() < 1e-5 and (start.sum(-1) - 1).abs().max() < 1e-5
    complete = (f[1:] - f[:-1] == 240) & ok[(f[:-1, None] + ar(241)).clamp_max(N - 1)].all(1)

    # Similarity in composition across all coordinates after a square-root
    # transform. Subtract the mean profile within layer and date by centering
    # coordinates. Also compare first differences on open paths only.
    def centered(z):
        z = z.sqrt()
        return z - z.mean(-1, keepdim=True)

    tests = []
    for keep in [ar(384) >= 0, other]:
        for i in range(3):
            target = centered(v[:, i, :, :, 0][:, :, keep])
            assert target.shape[:2] == (len(f), 16)
            diff = target.diff(dim=0)[complete]
            for weight in [0.0, 1.0 / 2048, 1.0 / 64, 1.0]:
                z = centered(((1 - weight) * regular + weight * start)[:, :, keep])
                delta = z.diff(dim=0)[complete]
                score = cos(target, z)
                change = cos(diff, delta)
                shifted = cos(diff, delta.roll(7, 0))
                tests.append(
                    dict(
                        n=len(diff),
                        kept=keep.sum(),
                        slice=i,
                        w=weight,
                        score=dist(score),
                        layer=score.mean(0),
                        wrong=cos(target, z.roll(1, 1)).mean(),
                        later=cos(target, z.roll(7, 0)).mean(),
                        change=dist(change),
                        different_layer=cos(diff, delta.roll(1, 1)).mean(),
                        shift=shifted.mean(),
                        late=score[f >= 19369].mean(),
                    )
                )
    a = y["lead"][:, 5]
    b = y["lead"][:, 15]
    both = (a[:, :, 0] == 1319).all(1) & (b[:, :, 0] == 1367).all(1)
    similarity = cos(a[:, :, 1].double(), b[:, :, 1].double())
    ff = cos(a[:, :, -2].double(), b[:, :, -2].double())
    stages = []
    for lo, hi in [(0, 2400), (2400, 6000), (6000, 10000), (10000, 19369), (19369, N)]:
        k = (d >= lo) & (d < hi)
        sel = both & k
        stages.append(
            dict(
                lo=lo,
                n=k.sum(),
                together=sel.sum(),
                direct=dist(similarity[sel]),
                net=dist(ff[k]),
                anti=(similarity[sel] < -0.95).sum(),
                opposed=((a[sel, :, 1] * b[sel, :, 1] < 0).all(1)).sum(),
            )
        )
    # Sensitivity of sparse first-difference associations to the largest
    # increments and chronology. The predecessor grid has only dozens of pairs.
    stability = []
    for i in [1, 5, 9, 13, 15]:
        s = y["sync"][support, i].double().mean(1)
        ok1 = complete & s[1:, 0].isfinite() & s[:-1, 0].isfinite() & ok[(f[1:] + 1).clamp_max(N - 1)]
        dz = s.diff(dim=0)[ok1][:, [2, 3, 4, 5]]
        dv = t.stack(
            [
                v[:, 0, i, 315, 0],
                v[:, 0, i, 315, 1],
                v[:, 2, i, 270, 0],
                v[:, 2, i, 270, 1],
                regular[:, i, 315],
                r[:, i, 315, 1],
                r[:, i, 270, 1],
            ],
            1,
        ).diff(dim=0)[ok1]
        n = len(dv)
        test = ar(n)
        pairs = test[None].expand(n, -1)[test[:, None] != test[None]].view(n, -1)
        loo = corr(dv[pairs][:, :, :, None], dz[pairs][:, :, None, :], 1)
        late = f[1:][ok1] > 3000
        stability.append(
            dict(
                block=i,
                n=n,
                full=corr(dv[:, :, None], dz[:, None]),
                noearly=corr(dv[late, :, None], dz[late, None]),
                minimum=loo.amin(0),
                maximum=loo.amax(0),
            )
        )
    publish(
        "profiletest",
        dict(d=f, start=start.float(), other=regular.float()),
        dict(
            tests=tests,
            stages=stages,
            first=history(
                d, t.stack([both, both & (similarity < -0.95), both & (similarity < -0.99)], 1)
            ),
            stability=stability,
        ),
    )
    # Direct matched matrices. Comparisons conditioned on the chosen addresses
    # being strong writers into the trio versus the remaining eligibility set.
    rows = []
    for k, end in req["segments"]:
        if "snap" + str(k) not in inputs:
            continue
        m = matrices(k)
        j = t.where(d == k)[0][0]
        one = ids[members[5]] % 1536
        two = ids[members[15]] % 1536
        u = t.where(one == 1319)[0][0]
        h = t.where(two == 1367)[0][0]

        def writer(layer, order):
            return m["model/transformer.blocks." + str(layer) + ".ff_out.weight"].T[order].double()

        x = writer(5, one)
        z = writer(15, two)
        powerx = x[:, axis].norm(dim=1) / x.norm(dim=1)
        powerz = z[:, axis].norm(dim=1) / z.norm(dim=1)
        retain = (powerx[:, None] >= powerx.topk(64).values[-1]) & (
            powerz[None] >= powerz.topk(64).values[-1]
        )

        def control(A, B):
            matrix = norm(A) @ norm(B).T
            measured = matrix[u, h]
            stronger = matrix.abs() >= measured.abs()
            return t.stack(
                [
                    measured,
                    stronger.sum(),
                    retain.sum(),
                    (retain & stronger).sum(),
                    stronger[u].sum(),
                    stronger[:, h].sum(),
                    matrix.abs().mean(),
                ]
            )

        measured = t.stack(
            [control(x, z), control(x[:, axis], z[:, axis]), control(x[:, other], z[:, other])]
        )
        # Fixed-panel first-position mean products have identifiable signs
        # only where all three entries are attributed to the same address.
        projected = t.stack([a[j, :, 1].double() / x[u, axis], b[j, :, 1].double() / z[h, axis]])
        if both[j]:
            assert (projected.std(1) / projected.mean(1).abs() < 1e-4).all()
        oriented = t.where(both[j], measured[:, 0] * projected[:, 0].prod().sign(), t.nan)
        # The native peaks can occur at different sites. Never add them
        # together or interpret as cancellation at one observed location.
        observed = t.full((2, 5), t.nan, device=dev, dtype=F)
        if k + 1 in visible:
            buf = fetch(k + 1)
            get, _, info = checked(k + 1, buf)
            assert info is not None
            arg = (
                t.frombuffer(buf, dtype=t.int32, offset=wire["update"]["arg"]["offset"], count=2 * U)
                .cuda()
                .view(2, U)[:, [8999, 24407]]
                .long()
            )
            sites = arg & 131071
            observed = t.stack(
                [
                    sites[:, 0] % 2048,
                    sites[:, 1] % 2048,
                    (sites[:, 0] == sites[:, 1]),
                    measured[0, 0] * (1 - 2 * (arg >> 17)).prod(1),
                    measured[1, 0] * (1 - 2 * (arg >> 17)).prod(1),
                ],
                1,
            )
        rows.append(
            dict(
                k=T(k, I),
                measured=measured,
                actual=observed,
                oriented=oriented,
                share=t.stack([powerx[u] ** 2, powerz[h] ** 2]),
                ranks=t.stack([(powerx >= powerx[u]).sum(), (powerz >= powerz[h]).sum()]),
                total=T(len(x) * len(z), I),
                mean=t.where(both[j], projected.mean(1), t.nan),
            )
        )
        tick("writer geometry " + str(k))
    table = stackmap(rows)
    publish("opposed", table, dict(rows=rows))


def globalpair():
    a, b = t.searchsorted(ids, T([8999, 24407], I)).unbind()
    assert (ids[a] == 8999) & (ids[b] == 24407)
    outside = ~t.isin(ar(384), T([315, 343, 270], I))
    results = []
    history0 = []
    for k, _ in req["segments"]:
        if "snap" + str(k) not in inputs:
            continue
        m = matrices(k)
        matrix = vectors(m)[2].double()
        assert (matrix.norm(dim=1) > 0).all()
        left = matrix[a]
        right = matrix[b]
        joint = (left * right).abs().masked_fill(~outside, -1.0)
        trimmed = outside & ~t.isin(ar(384), joint.topk(16).indices)
        centered = matrix - t.stack([matrix[i].mean(0) for i in members])[blocks]

        def rank(x):
            x = norm(x)
            compare = (x[a] * x[b]).sum()
            total = stronger = population = near = 0
            winners = []
            # fp64, all cross-layer pairs once. Compare to a direct sum with margin
            # 1e-11, excluding the nominated pair from the strict competitor count.
            for i, idx in enumerate(members[:-1]):
                after = t.where(blocks > i)[0]
                signs = x[idx] @ x[after].T
                mag = signs.abs()
                total += mag.numel()
                stronger = stronger + (mag > compare.abs() + 1e-11).sum()
                near = near + ((mag - compare.abs()).abs() <= 1e-11).sum()
                population = population + (mag >= 0.8).sum()
                if i == 5:
                    q = t.searchsorted(idx, a)
                    p = t.searchsorted(after, b)
                    assert (signs[q, p] - compare).abs() < 1e-11
                omit = (idx[:, None] == a) | (idx[:, None] == b) | (after == a) | (after == b)
                off = mag.masked_fill(omit, -1).argmax()
                u, v = off // len(after), off % len(after)
                winners.append(t.stack([ids[idx[u]], ids[after[v]], signs[u, v]]))
            rival = t.stack(winners)
            best = rival[rival[:, 2].abs().argmax()]
            return t.stack([compare, T(total), stronger + 1, near, population, *best.unbind()])

        scores = t.stack(
            [rank(matrix), rank(matrix[:, outside]), rank(matrix[:, trimmed]), rank(centered[:, outside])]
        )
        projected = t.stack([left, right])[:, outside]
        history0.append(projected)
        item = dict(
            day=T(k, I),
            ranking=scores,
            negative=(projected.prod(0) < 0).sum(),
            mass=joint[~trimmed & outside].sum() / joint[outside].sum(),
        )
        results.append(item)
        publish("pair" + str(k), item, item)
    trajectories = norm(t.stack(history0).transpose(0, 1))
    sim = trajectories @ trajectories.transpose(1, 2)
    cross = trajectories[0] @ trajectories[1].T
    table = stackmap(results)
    publish(
        "direction",
        dict(**table, sim=sim, cross=cross),
        dict(
            days=table["day"],
            own=sim[:, :, -1],
            first_to_final=cross[:, -1],
            final_to_second=cross[-1],
            opposition=cross.diag(),
        ),
    )


def within_prompts():
    hosts, block = original_panel()
    assert mask[8999] and mask[24407]
    axis = T([315, 343, 270], I)
    first = t.full((50304,), len(hosts), dtype=I, device=dev)
    first.scatter_reduce_(0, hosts[:, 0], ar(len(hosts)), reduce="amin")
    unique = first[hosts[:, 0]] == ar(len(hosts))
    assert unique.sum() >= 10
    for k, _ in req["segments"]:
        if "snap" + str(k) not in inputs:
            continue
        m = matrices(k)
        model = {
            name.removeprefix("model/transformer."): v
            for name, v in m.items()
            if name.startswith("model/")
        }
        x = model["wte.weight"][hosts]
        captured = {}
        for i in range(16):
            x, prod, mid, *_ = block(model, i, x, record=True)
            if i in (5, 15):
                u = 1319 if i == 5 else 1367
                unit = (
                    prod[:, :2, u, None].double() * model[f"blocks.{i}.ff_out.weight"][axis, u].double()
                )
                before = mid[:, :2, axis].double()
                after = x[:, :2, axis].double()
                captured[i] = t.stack([before, unit, after - before, after], 2)
        # All quantities read on the clean pass. Decomposition of a sum only.
        result = []
        for p, keep in [(0, ar(len(hosts)) >= 0), (0, unique), (1, ar(len(hosts)) >= 0)]:
            _, enter, write5, mid5 = captured[5][keep, p].unbind(1)
            a, exit0, write15, b = captured[15][keep, p].unbind(1)
            n = len(a)

            def centered0(q):
                return q - q.mean(0)

            def fraction(x, y):
                return div(x.square().sum(), y.square().sum())

            def flat(x, y):
                return cos(x.flatten(), y.flatten())

            def check(u):
                shifted = u[(ar(n)[:, None] + ar(1 + n)[1:-1]) % n]
                av = centered0(a)
                change = centered0(u)
                shifted_error = (
                    (a[:, None] + shifted).square().sum((0, 2))
                    - n * (a.mean(0) + u.mean(0)).square().sum()
                ) / av.square().sum()
                return dict(
                    mean=fraction(a + u.mean(0), a),
                    total=fraction(a + u, a),
                    direction=flat(a, u),
                    centered=flat(av, change),
                    relative=div(change.norm(), av.norm()),
                    remaining=fraction(av + change, av),
                    per=div((av + change).square().sum(0), av.square().sum(0)),
                    shifted=dist(shifted_error),
                    smaller=((a + u).norm(dim=1) < a.norm(dim=1)).sum(),
                )

            assert t.allclose(a + write15, b)
            # Variance decomposes with the covariance of the remaining write.
            result.append(
                dict(
                    n=n,
                    pre=dist(a.norm(dim=1)),
                    out=dist(b.norm(dim=1)),
                    pair=flat(enter, exit0),
                    joint=flat(centered0(enter), centered0(exit0)),
                    cor=corr(enter, exit0),
                    entry_alignment=flat(centered0(enter), centered0(a)),
                    block_alignment=flat(centered0(write5), centered0(write15)),
                    after5=flat(centered0(mid5), centered0(a)),
                    unit=check(exit0),
                    rest=check(write15 - exit0),
                    whole=check(write15),
                    position=cos(enter, exit0),
                    by_channel=t.stack([a.mean(0), exit0.mean(0), b.mean(0)]),
                )
            )
            result[-1]["position"] = dist(result[-1]["position"])
        publish(
            "host" + str(k),
            dict(first=captured[5].float(), last=captured[15].float()),
            dict(day=k, groups=result),
        )


def variation():
    assert not any(k.startswith(("obs", "snap")) for k in inputs)
    outputs = []
    chart = []
    for k in (0, 1000, 2400, 2880, 4320, 6960, 9600, 14400, 19200, 24840, 29052):
        packet = loadpart("host" + str(k))
        a, enter, ff5, out = packet["first"][:, 0].double().unbind(1)
        r, exit0, ff15, b = packet["last"][:, 0].double().unbind(1)
        assert t.allclose(a + ff5, out, rtol=1e-5, atol=0.0005)
        assert t.allclose(r + ff15, b, rtol=1e-5, atol=0.0005)
        parts = t.stack([a, enter, ff5 - enter, r - out, exit0, ff15 - exit0, b], 1)
        n = len(r)

        def study(index):
            x = parts[index]
            y = r[index]
            z = x - x.mean(1, keepdim=True)
            t0 = y - y.mean(1, keepdim=True)
            u = t0[:, :, None, :]
            coeff = (z * u).sum((1, 3)) / u.square().sum((1, 3))
            mean = (x.mean(1) * y.mean(1)[:, None]).sum(2) / y.mean(1).square().sum(1, keepdim=True)
            assert (coeff[:, :4].sum(1) - 1).abs().max() < 3e-5
            assert (mean[:, :4].sum(1) - 1).abs().max() < 3e-5
            assert (coeff[:, :6].sum(1) - coeff[:, 6]).abs().max() < 3e-5
            return t.stack([coeff, mean], 1)

        signed = study(ar(n)[None])[0]
        loo = study(ar(n).expand(n, -1)[ar(n)[:, None] != ar(n)].view(n, n - 1))
        trim = study((r - r.mean(0)).norm(dim=1).argsort()[:-13][None])[0]

        def fit(source):
            # Omitted-host scalar regression of pre-B15 residual on a candidate
            # signal with a three-coordinate intercept. Repeated tokens can recur.
            def other(x):
                return (x.sum(0) - x) / (n - 1)

            x0 = other(source)
            y0 = other(r)
            beta = div(
                (other(source * r) - x0 * y0).sum(1), (other(source.square()) - x0.square()).sum(1)
            )
            residual = r - y0 - beta[:, None] * (source - x0)
            return 1 - residual.square().sum() / (r - y0).square().sum()

        def centered(x):
            return (x - x.mean(0)).flatten()

        compare = t.stack([cos(centered(x), centered(exit0)) for x in (enter, out, r)])
        # Three channels measured on identical hosts before and after centering.
        outputs.append(
            dict(
                day=k,
                coefficient=signed,
                trimmed=trim,
                low=loo.amin(0),
                high=loo.amax(0),
                alignment=compare,
                skill=t.stack([fit(x) for x in (enter, ff5 - enter, out, exit0)]),
            )
        )
        chart.append(t.cat([T([k]), compare, signed[0, :4]]))
    data = t.stack(chart)
    # Pre-positioned marks, no inference in the renderer.
    publish(
        "covariance",
        dict(data=data),
        dict(rows=outputs, x=94 + data[:, 0] / 29052 * 826, y=110 - 100 * data[:, 1:4]),
    )
