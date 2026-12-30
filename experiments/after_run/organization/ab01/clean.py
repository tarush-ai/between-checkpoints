"""Clean Reference B. No edit arguments exposed. All responses measured on the original panel or B2 prefixes."""

seven = T([315, 343, 270, 65, 332, 131, 248], I)
more = t.isin(ar(384), seven)
selected = T([315, 343, 270, 65, 332, 131, 248, 193], I)
spaces = [trio, ~trio, ~more, trio | ~trio]


def weights_at(k):
    return {
        name.removeprefix("model/transformer."): v
        for name, v in matrices(k).items()
        if name.startswith("model/")
    }


def error_covariance(y, parts):
    # Orthogonal residual after projection on the actual target, descriptive only.
    y = op.cent(y)
    p = op.cent(parts)
    energy = y.square().sum()
    coef = t.einsum("hpc,hc->p", p, y) / energy
    err = p - y[:, None] * coef[None, :, None]
    gram = t.einsum("hpc,hqc->pq", err, err) / energy
    return dict(
        gram=gram,
        coef=coef,
        cor=op.ratio(gram, gram.diag().sqrt()[:, None] * gram.diag().sqrt()[None]),
    )


def peer_cost(X, units, cols, target, tokens, foc):
    # Predict target from the observed sum after omitting each summand arithmetically.
    # Reshaping unpacks all held-token training folds into a batched contraction.
    keep = (tokens[:, None] != tokens[None]).double()
    keep /= keep.sum(1, True)
    B = target - keep @ target
    null = B.square().sum()

    def skill(x):
        # [128,unit,3]
        mu = t.einsum("ij,juk->iuk", keep, x)
        y = keep @ target
        b = keep @ (x * target[:, None]).sum(-1) - (mu * y[:, None]).sum(-1)
        a = keep @ x.square().sum(-1) - mu.square().sum(-1)
        return (
            1
            - (B[:, None] - op.ratio(b, a)[:, :, None] * (x - mu)).square().sum((0, 2))
            / null
        )

    baseline = ds.held_skill(X, target, tokens)
    writes = units.double()[:, :, None] * cols.double()
    costs = baseline - skill(X[:, None] - writes)
    idx = t.where(ids[members[5]] == foc)[0]
    assert len(idx) == 1 and costs.isfinite().all()
    j = idx[0]
    order = costs.argsort(descending=True)
    return dict(
        baseline=baseline,
        cost=costs,
        rank=(costs > costs[j]).sum() + 1,
        focal=costs[j],
        top=ids[members[5]][order[:5]],
        best=costs[order[:5]],
        worst=costs[order[-1]],
        n=T(len(costs), I),
        negative=(costs < 0).sum(),
    )


def readout_geometry(w, i, h, up, gate):
    # Derivatives of products w.r.t. a coordinate in incoming residual, for all eligible readers.
    ids0 = ids[members[i]] % 1536
    x = h[:, 0].double()
    u, g0 = [a[ids0].double() for a in w[f"blocks.{i}.ff_proj.weight"].chunk(2)]
    gamma = w[f"blocks.{i}.ff_norm.weight"].double()
    rms = (x.square().mean(1, True) + 1e-6).sqrt()

    def derivative(a):
        y = a * gamma
        return (
            y[:, selected][None]
            - (x @ y.T)[:, :, None]
            * x[:, None, selected]
            / (384 * rms.square()[:, :, None])
        ) / rms[:, :, None]

    a, b = up[:, 0, ids0].double(), gate[:, 0, ids0].double()
    sig = b.sigmoid()
    delta = (b * sig)[:, :, None] * derivative(u) + (a * sig * (1 + b * (1 - sig)))[
        :, :, None
    ] * derivative(g0)
    exposure = (x * gamma).square()
    exposure = exposure / exposure.sum(1, True)
    return t.stack(
        [
            gamma[selected],
            u[:, selected].norm(dim=0),
            g0[:, selected].norm(dim=0),
            exposure[:, selected].mean(0),
            delta.square().mean((0, 1)).sqrt(),
            (delta * x[:, None, selected]).square().mean((0, 1)).sqrt(),
        ],
        -1,
    )


def clean_eval(k, w, hosts, block, expected, anchor):
    saved = {"alt": []}

    def observe(w, i, x, *, record):
        result = block(w, i, x, record=True)
        absolute = result[0].abs()
        saved["alt"].append(
            t.stack(
                [
                    absolute[:, 1:].flatten(1).median(1).values,
                    absolute[:, :, ~trio].flatten(1).median(1).values,
                    absolute[:, :, ~more].flatten(1).median(1).values,
                    absolute[:, 1:].flatten(1).quantile(0.75, dim=1),
                ],
                1,
            )
        )
        if anchor:
            out, z, h, q, key, up, gate = result
            saved[i] = readout_geometry(w, i, h, up, gate)
            if i in (5, 15):
                saved["z" + str(i)] = z[:, 0, ids[members[i]] % 1536]
                saved["h" + str(i)] = h[:, :2].double().clone()
        return result

    packet = op.acquire(w, hosts, observe)
    # Anchor days also freeze alternative denominators on exactly the same calls.
    if anchor:
        out = ds.clean_day(packet, expected)
        assert t.equal(out["hit"], out["individual"][:, 2])
    else:
        out = {}
    return packet, out, saved


def anchor_day(k, w, packet, out, saved, tokens, fixed, random_axes):
    # Compare to the archived clean first columns before interpreting any new operands.
    cached = loadpart("host" + str(k))
    P = packet["parts"]
    X = P[:, :32].sum(1)
    Z = packet["unit15"]
    for i, label in [(5, "first"), (15, "last")]:
        baseline = cached[label][:, 0].double()
        for r, v in [
            (0, saved["h" + str(i)][:, 0, axes]),
            (1, packet["unit" + str(i)][:, axes]),
            (3, packet["start"][:, i, axes].double()),
        ]:
            assert t.equal(v.float(), baseline[:, r].float()), ("host order", k, i, r)
    assert t.allclose(X, saved["h15"][:, 0], rtol=1e-9, atol=1e-9)
    readers = t.stack([saved[i] for i in range(16)])
    col = w["blocks.5.ff_out.weight"][axes][:, ids[members[5]] % 1536].T
    A = P[:, :13].sum(1)
    unit = packet["unit5"]
    peer = peer_cost(A[:, axes], saved["z5"], col, X[:, axes], tokens, 8999)
    components = t.stack(
        [unit, A - unit, P[:, :12].sum(1), P[:, 12] - unit, A, X - A], 1
    )
    cm = error_covariance(X[:, axes], components[:, :, axes])
    row = dict(
        day=T(k, I),
        readers=readers,
        **{"peer" + n: z for n, z in peer.items()},
        **{"residual" + n: z for n, z in cm.items()},
    )
    for i in [5, 15]:
        row["factors" + str(i)] = packet["factors" + str(i)][:, :2]
        row["slopes" + str(i)] = packet["slope" + str(i)]
        s = packet["slope" + str(i)]
        val = []
        for a in s:
            amp = op.cent(a[:, 0])
            observational = (amp @ op.cent(a[:, 1])) / amp.square().sum()
            val.append(
                t.stack(
                    [
                        observational,
                        a[:, 2].mean(),
                        a[:, 3].mean(),
                        a[:, 4].mean() - 1,
                        a[:, 4].median() - 1,
                        (a[:, 4].abs() < 1).double().mean(),
                        corr(a[:, 0], a[:, 5]),
                    ]
                )
            )
        row["response" + str(i)] = t.stack(val)
    phases = P[:, :32].cumsum(1)
    # Temporal comparison on clean prompts. Terminal axis is explicitly retrospective.
    path = []
    levels = []
    ratios = []
    pc = []
    for m in spaces:
        x = X[:, m]
        y = Z[:, m]
        line = op.line(x, y)
        c = op.cent(x)
        axis = op.unit(fixed[m])
        current = op.unit(w["blocks.15.ff_out.weight"][m, 1367].double())
        h = op.cent(phases[:, :, m])
        train = tokens % 2 == 0
        a = op.cent(x[train])
        v = t.linalg.eigh(a.T @ a).eigenvectors[:, -1]
        b = op.cent(x[~train])
        pc.append(
            t.stack(
                [
                    (b @ v).square().sum() / b.square().sum(),
                    (b @ current).square().sum() / b.square().sum(),
                    (b @ axis).square().sum() / b.square().sum(),
                    train.sum(),
                ]
            )
        )
        levels.append(
            t.stack(
                [
                    (h @ q).square().sum(0) / h.square().sum((0, 2))
                    for q in (axis, current, v)
                ]
            )
        )
        inc = op.cent(P[:, 13:32, m])
        gross = inc.norm(dim=(0, 2))
        denom = c.norm()
        path.append(
            t.stack(
                [
                    gross.sum() / denom,
                    inc.sum(1).norm() / denom,
                    gross.max() / denom,
                    gross.argmax() + 13,
                    (inc * c[:, None]).sum((0, 2)).abs().sum() / denom.square(),
                ]
            )
        )
        ratios.append(
            t.cat(
                [
                    line[:9],
                    t.stack(
                        [
                            op.cent(x + P[:, 32, m]).square().sum() / denom.square(),
                            denom.square() / op.cent(X).square().sum(),
                        ]
                    ),
                ]
            )
        )
    row.update(
        lines=t.stack(ratios),
        heldPC=t.stack(pc),
        levels=t.stack(levels),
        path=t.stack(path),
    )
    # Nontrio random trios chosen once, common to all dates. Do not privilege large elements.
    cx = op.cent(X[:, random_axes])
    cy = op.cent(Z[:, random_axes])
    orig = cx.square().sum((0, 2))
    remainder = (cx + cy).square().sum((0, 2)) / orig
    row["random"] = remainder
    row["axes"] = random_axes
    row["randomQ"] = quant(remainder)
    sides = op.cent(packet["start"][:, :, selected].double())
    row["side"] = t.stack(
        [
            corr(sides[:, :, [0]], sides),
            sides.norm(dim=0),
            packet["start"][:, :, selected].double().mean(0),
        ],
        -1,
    )
    # Local first-order contributions to the empirical amplitude slope. Center at each host
    # and use the mean analytic product gradient, with the ratio partition kept explicit.
    h = saved["h15"][:, 0]
    D = w["blocks.15.ff_out.weight"][:, 1367].double()
    gamma = w["blocks.15.ff_norm.weight"].double()
    u, g0 = [v[1367].double() * gamma for v in w["blocks.15.ff_proj.weight"].chunk(2)]
    e = op.unit(D * trio)
    a = op.cent(h @ e)
    s = (h.square().mean(1, True) + 1e-6).sqrt()
    up, gate = (h / s @ t.stack([u, g0]).T).unbind(1)
    sig = gate.sigmoid()
    derivative = (gate * sig)[:, None] * u + (up * sig * (1 + gate * (1 - sig)))[
        :, None
    ] * g0
    derivative = (
        (derivative - h * ((derivative * h).mean(1, True) / s.square()))
        / s
        * D[trio].norm()
    )
    empirical = a @ op.cent(h) / a.square().sum()
    avg = derivative.mean(0)
    row["gradient"] = t.stack([empirical, avg])
    row["linear"] = t.stack(
        [
            avg @ e,
            avg[trio] @ empirical[trio] - avg @ e,
            avg[more & ~trio] @ empirical[more & ~trio],
            avg[~more] @ empirical[~more],
            avg @ empirical,
            ((h * derivative).sum(1)).abs().median(),
        ]
    )
    assert t.allclose(
        derivative @ e, packet["slope15"][0, :, 4] - 1, atol=1e-9, rtol=1e-9
    )
    return row


def reduce_day(k, p, saved, expected):
    x = p["start"]
    s = p["scale"]
    y = x[:, :, axes]
    end = y[:, [0, 15]].abs().amax(1, True)
    large = y.abs() > 100 * s
    peak = p["peak"][:, :, axes]
    higher = y.abs() > end
    stable = (
        (
            y[:, :, 1:]
            / y[:, :, :1]
            / T([-0.48577985167503357, 0.32961806654930115], t.float32)
            - 1
        )
        .abs()
        .lt(0.2)
        .all(-1)
    )
    rare = p["rare"]
    allgood = peak & higher & large
    gate = stable & rare
    joint = (allgood.all(2) & gate)[:, 6:14].all(1)
    alone = allgood[:, 6:14].all(1)
    n = t.cat([alone.sum(0), large[:, 6:14].all(1).sum(0), joint.sum().view(1)])
    assert t.equal(n, expected[:7]) and t.equal(joint, alone[:, 2])
    assert s.isfinite().all() and (s > 0).all()
    R = p["parts"][:, :32].sum(1)
    z = p["unit15"]
    X = op.cent(R)
    Z = op.cent(z)
    energy = X.square().sum()
    width = op.unit(z[z.norm(dim=1).argmax()])

    def sub(m):
        a = X[:, m]
        b = Z[:, m]
        e = op.unit(width[m])
        c = paired(a, b)
        scale = div(b.norm(), a.norm())
        total = a.square().sum()
        pr = (a @ e).square().sum() / total
        return t.stack(
            [
                pr,
                c,
                scale,
                1 - pr,
                pr - c.square(),
                (scale + c).square(),
                (a + b).square().sum() / total,
                op.cent(p["start"][:, -1, m].double()).square().sum() / total,
                total / energy,
            ]
        )

    return dict(
        day=T(k, I),
        start=y,
        scale=s,
        alt=t.stack(saved["alt"], 1),
        peak=peak,
        higher=higher,
        stable=stable,
        rare=rare,
        joint=joint,
        allratio=(x.abs() / s).median(0).values,
        above=(x.abs() > 100 * s).sum(0).to(t.uint8),
        otherStart=x[:, :, selected[3:]],
        budget=t.stack([sub(m) for m in spaces]),
        factor=t.stack(
            [
                p["factors5"][:, 0].double().mean(0),
                p["factors15"][:, 0].double().mean(0),
            ]
        ),
        slope=p["slope15"][:, :, 4].mean(1) - 1,
    )


def run_anchors():
    hosts, block = original_panel()
    clock = loadpart("clocks")
    assert t.equal(days, clock["day"])
    g.manual_seed(6198001)
    random_axes = ar(384)[~trio][
        t.rand((96, 381), device=dev, generator=g).argsort(1)[:, :3]
    ]
    # Endpoint first inside the anchor job supplies the frozen axis. No second forward.
    fixed = None
    rows = []
    for k in reversed(ds.HOST_DAYS):
        j = t.searchsorted(days, T(k, I))
        assert days[j] == k
        w = weights_at(k)
        if fixed is None:
            fixed = w["blocks.15.ff_out.weight"][:, 1367].double().clone()
        p, out, saved = clean_eval(k, w, hosts, block, clock["counts"][j], True)
        row = anchor_day(k, w, p, out, saved, hosts[:, 0], fixed, random_axes)
        small = reduce_day(k, p, saved, clock["counts"][j])
        rows.append(small)
        assert t.allclose(row["lines"][:, 7], small["budget"][:, 6], atol=1e-8)
        publish(
            "anchor" + str(k),
            dict(**row, **out, fixed=fixed),
            dict(
                day=k,
                count=out["counts"],
                lines=row["lines"],
                path=row["path"],
                heldPC=row["heldPC"],
                response5=row["response5"],
                response15=row["response15"],
                linear=row["linear"],
                peerRank=row["peerrank"],
                top=row["peertop"],
                costs=row["peerbest"],
                focal=row["peerfocal"],
                n=row["peern"],
                negative=row["peernegative"],
                residual=row["residualcor"],
                gram=row["residualgram"],
                coef=row["residualcoef"],
                randomQ=row["randomQ"],
                side=row["side"][[5, 6, 13, 15]],
                readers=row["readers"][[1, 5, 15]],
                mean=out["triomeanShare"],
                shares=out["triovariationShare"],
                fullShares=out["fullvariationShare"],
            ),
        )
    table = stackmap(rows[::-1])
    publish(
        "panelgrid",
        table,
        dict(
            day=table["day"],
            slopes=table["slope"],
            factor=table["factor"],
            joint=table["joint"].sum(1),
        ),
    )


def run_crossings():
    hosts, block = original_panel()
    clock = loadpart("clocks")
    last = None
    cap = 0
    for lo, hi in req["segments"]:
        rows = []
        for k in range(lo, hi):
            if "snap" + str(k) not in inputs:
                continue
            assert k not in ds.HOST_DAYS
            j = t.searchsorted(days, T(k, I))
            assert days[j] == k
            expected = clock["counts"][j]
            w = weights_at(k)
            p, _, saved = clean_eval(k, w, hosts, block, expected, False)
            a = reduce_day(k, p, saved, expected)
            a.update(secants(w, p, hosts[:, 0]))
            rows.append(a)
            cap += 1
        if rows:
            tab = stackmap(rows)
            publish(
                "band" + str(lo),
                tab,
                dict(
                    days=tab["day"][[0, -1]],
                    n=len(rows),
                    joint=tab["joint"].sum(1),
                    line=tab["budget"][-1, 0],
                    slope=tab["slope"][-1],
                    channels=tab["allratio"][-1, 6, selected],
                    secant=tab["secant"][-1],
                    branches=tab["branches"][-1, 0],
                    errors=tab["errors"].amax(0),
                ),
            )
    assert cap == 1237


def run_prefix():
    hosts, block = original_panel()
    panel = loadpart("panelgrid")
    assert t.equal(T(ds.HOST_DAYS, I), panel["day"])
    # Cyclic row permutation lets us test the same initial token in a different batch slot.
    perm = ar(128).roll(29)
    tok = hosts[perm, 0]
    dif = tok[:, None] != tok[None, :]
    donor = tok[(dif.float() * t.rand((128, 128), generator=g, device=dev)).argmax(1)]
    assert (donor != tok).all()
    base0 = tok[:, None].expand(128, 64).contiguous()
    p = ar(64)
    tests = [
        base0,
        t.where(p == 0, donor[:, None], base0),
        t.where(p == 0, 50279, base0),
        t.where(p == 31, donor[:, None], base0),
    ]
    view = T([0, 1, 2, 3, 7, 15, 30, 31, 32, 33, 35, 39, 47, 63], I)
    results = []
    for k, _ in req["segments"]:
        assert k in ds.HOST_DAYS
        w = weights_at(k)
        stable = loadpart("anchor" + str(k))

        def forward(h):
            x = w["wte.weight"][h]
            coords = []
            factors = []
            for i in range(16):
                x, z, mid, *_ = block(w, i, x, record=True)
                coords.append(x[:, :, selected])
                if i in (5, 15):
                    factors.append(z[:, :, 1319 if i == 5 else 1367])
            return t.stack(factors, 2).double(), t.stack(coords, 2).double()

        data = [forward(t0) for t0 in tests]
        z = t.stack([v[0] for v in data])
        y = t.stack([v[1] for v in data])
        original = t.stack(
            [stable["factors" + str(i)][perm, 0, 2] for i in (5, 15)], 1
        ).double()
        # Actual position-one products where the same token occurs in our repeated panel.
        natural = t.stack(
            [stable["factors" + str(i)][:, 1, 2] for i in (5, 15)], 1
        ).double()
        eq = hosts[:, 1, None] == tok[None]
        j = eq.long().argmax(1)
        matched = []
        for take in (hosts[:, 0] == hosts[:, 1], hosts[:, 0] != hosts[:, 1]):
            include = take & eq.any(1)
            c = natural[include]
            b0 = z[0, j[include], 0]
            values = t.full((4, 2), t.nan, device=dev, dtype=F)
            if len(c):
                values = t.stack(
                    [
                        op.ratio(c.abs().median(0).values, b0.abs().median(0).values),
                        (c.abs() > b0.abs()).double().mean(0),
                        op.ratio((c - b0).abs().amax(0), b0.square().mean(0).sqrt()),
                        (c.sign() == b0.sign()).double().mean(0),
                    ]
                )
            matched.append(
                t.cat([T([len(c), hosts[include, 1].unique().numel()])[None], values])
            )
        dz = z - z[:1]
        base = z[0, :, :1]
        norm0 = base.square().mean(0).sqrt()
        floor = (z[0] - base).abs().amax((0, 1)) / norm0[0]
        slot = (original - base[:, 0]).abs().amax(0) / norm0[0]
        assert t.isfinite(z).all() and t.isfinite(y).all()
        # The mid break cannot influence a preceding token. This also estimates batch noise.
        before = dz[3, :, :31].abs().amax((0, 1)) / norm0[0]
        rel = t.stack([(v - base).square().mean(0).sqrt() / norm0 for v in z])
        ratio = op.ratio(z.abs().median(1).values, base.abs().median(0).values)
        dy = y - y[:1, :, :1]
        alt = op.ratio(
            dy.square().mean(1).sum(-1).sqrt(),
            y[0, :, :1].square().mean(0).sum(-1).sqrt(),
        )
        row = dict(
            day=T(k, I),
            natural=t.stack(matched),
            amplitude=(z.abs() > base.abs()).double().mean(1),
            exact=(z[0] == base).all(1).sum(0),
            spread=alt[0].amax(0),
            floor=floor,
            slot=slot,
            before=before,
            ratio=ratio,
            rel=rel,
            level=alt,
            deviation=quant(dz.abs().flatten(1, 2).transpose(0, 1)),
            stable=(z[0].abs().argmax(1) == 0).sum(0),
            equalEOS=(tok == 50279).sum(),
            native=norm0[0],
            common=(z[0].sign() == base.sign()).all(1).sum(0),
        )
        results.append(row)
        publish(
            "prefix" + str(k),
            dict(**row, donor=donor, hosts=perm, profile=z),
            dict(
                day=k,
                slot=slot,
                floor=floor,
                before=before,
                sign=row["common"],
                first=row["stable"],
                scale=norm0[0],
                equalEOS=row["equalEOS"],
                ratio=ratio[:, view],
                rms=rel[:, view],
                depth=alt[1, 1],
                late=alt[3, 32],
                matched=row["natural"],
                amplitude=row["amplitude"][:, view],
                exact=row["exact"],
                spread=row["spread"],
                positions=view,
            ),
        )
    z = stackmap(results)
    publish(
        "boundary",
        z,
        dict(
            day=z["day"],
            matched=z["natural"][-1],
            amplitude=z["amplitude"][:, 1, 1],
            exact=z["exact"],
            before=z["before"],
            spread=z["spread"].amax(1),
            floor=z["floor"],
            slot=z["slot"],
            first=z["stable"],
            near=z["ratio"][:, 1, 1],
            far=z["ratio"][:, 1, 63],
            eos=z["ratio"][:, 2, 1],
            mid=z["ratio"][:, 3, 32],
        ),
    )


def secants(w, p, tokens):
    # Every unordered clean host pair once. No hybrid hidden states or extra forwards.
    h = p["parts"][:, :32].sum(1)
    D = w["blocks.15.ff_out.weight"][:, 1367].double()
    norm = D[trio].norm()
    gamma = w["blocks.15.ff_norm.weight"].double()
    e = op.unit(D * trio)
    a = h @ e
    rows = t.stack(
        [v[1367].double() * gamma for v in w["blocks.15.ff_proj.weight"].chunk(2)]
    )
    r = (h.square().mean(1) + 1e-6).rsqrt()
    b = h @ rows.T
    u, q = (b * r[:, None]).unbind(1)
    sig = q.sigmoid()
    v = q * sig
    z = norm * u * v
    actual = p["factors15"][:, 0, 2].double() * norm
    assert t.allclose(z, p["slope15"][0, :, 1], atol=1e-9, rtol=1e-9)
    i, j = t.triu_indices(len(h), len(h), offset=1, device=dev)

    def d(x):
        return x[i] - x[j]

    def avg(x):
        return (x[i] + x[j]) * 0.5

    sv = t.where(d(q) == 0, (sig * (1 + q * (1 - sig)))[i], d(v) / d(q))
    link = norm * t.stack([avg(v), avg(u) * sv], 1)
    scale = -r[i] * r[j] / (1 / r[i] + 1 / r[j]) / 384
    B = a[:, None] * (rows @ e)
    Y = h[:, trio] @ rows[:, trio].T
    rest = more & ~trio
    num = t.stack(
        [B, Y - B, h[:, rest] @ rows[:, rest].T, h[:, ~more] @ rows[:, ~more].T], 1
    )
    sq = t.stack(
        [
            a.square(),
            h[:, trio].square().sum(1) - a.square(),
            h[:, rest].square().sum(1),
            h[:, ~more].square().sum(1),
        ],
        1,
    )
    direct = d(num) * avg(r)[:, None, None]
    denom = (d(sq) * scale[:, None])[:, :, None] * avg(b)[:, None]
    # [pair, space, direct/denominator, up/gate]
    parts = t.stack([direct, denom], 2) * link[:, None, None]
    discrepancy = (parts.sum((1, 2, 3)) - d(z)).abs().max()
    assert discrepancy < 1e-8 * (1 + d(z).abs().max())
    first = ~(tokens[:, None] == tokens[None]).tril(-1).any(-1)
    devs = op.cent(h[:, trio]).norm(dim=1)
    trim = devs.argsort().argsort() < 115
    keep = t.stack([t.ones_like(first), first, trim])
    wt = (keep[:, i] & keep[:, j]) * d(a)
    wt = wt / (wt @ d(a))[:, None]
    contributions = (wt @ parts.flatten(1)).reshape(3, 4, 2, 2)
    obs = wt @ d(z)
    assert t.allclose(contributions.sum((1, 2, 3)), obs, atol=1e-8, rtol=1e-8)

    # Collapse pair coefficients before multiplying coordinates. Each difference
    # contributes once to its positive host and once to its negative host.
    def scatter(x):
        y = t.zeros((len(h), x.shape[1]), dtype=x.dtype, device=dev)
        return y.index_add_(0, i, x).index_add_(0, j, -x)

    top = scatter(wt[0, :, None] * link * avg(r)[:, None])
    bot = scatter(wt[0, :, None] * link * avg(b) * scale[:, None])
    coords = (top.T @ h) * rows + (bot.T @ h.square())
    assert t.allclose(
        coords[:, ~more].sum(1), contributions[0, 3].sum(0), atol=1e-8, rtol=1e-8
    )
    stats = t.stack(
        [
            keep.sum(1),
            obs,
            wt @ d(actual),
            keep.double() @ (p["slope15"][0, :, 4] - 1) / keep.sum(1),
            *contributions.sum((2, 3)).T,
        ],
        1,
    )
    return dict(
        secant=stats,
        branches=contributions,
        coords=coords,
        errors=t.stack([discrepancy, (z - actual).abs().max()]),
    )
