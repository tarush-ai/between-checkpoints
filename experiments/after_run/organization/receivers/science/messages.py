"""Cross a signed residual displacement with an intact causal boundary."""


def get_assets():
    global lexmodel, enc, vocab
    lexmodel = json.loads(raw("assettok"))["model"]
    vocab = {v: i for i, v in enumerate(json.loads(raw("assetvocab")))}
    enc = tokenizer()
    for word in [" an", " a", " is", " are", " was", " were", " the", "."]:
        assert int(enc([word])[0][0, 0]) == vocab[word]


def stats_ci(z):
    if not len(z):
        return dict(n=0)
    z = z.double()
    return dict(n=len(z), mean=z.mean(0), ci=quant(z[samples(len(z))].mean(1)))


def endpoint(w, b, y, pos, shift, clamp=None):
    # Shift [arm,row,D]. Preserve every other position, including other tokens' KV sources.
    ix = ar(len(pos))
    final = []
    for v in shift.split(max(1, min(48, 32768 // (len(y) * y.size(1))))):
        stepcheck()
        x = y.expand(len(v), -1, -1, -1).clone()
        x[:, ix, pos] += v.to(x)
        x = x.flatten(0, 1)
        for layer in range(b + 1, 16):
            if clamp is not None and layer == clamp[0]:
                x = x + clamp[1].repeat(len(v), 1, 1)
            else:
                x = block(w, layer, x)
        final.append(x.view(len(v), *y.shape)[:, ix, pos].double())
    return cat(final)


def probscore(w, end, opts, den=None):
    # Bounded vocabulary materialization. All scores are computed at the exact same site.
    z = project(w, end, den)
    l = z.log_softmax(-1)
    return z, l, l.gather(-1, opts)


def response(w, b, y, pos, opts, write, extensive=False):
    # rows are contiguous A,B pairs. write [N,D]. Both donors, including their sign and norm.
    n = len(y)
    other = ar(n) ^ 1
    v = stack([write, write[other]]).double()
    zero = write.double() * 0
    base = endpoint(w, b, y, pos, -write[None])[0]
    r = radius(base)
    clean = endpoint(w, b, y, pos, zero[None])[0]
    z, l, p = probscore(w, base, opts)

    def compare(x, rr=None):
        out, lp, q = probscore(w, x, opts, rr)
        delta = out - z
        return join2(
            *(q - p).unbind(-1),
            margin(delta, opts),
            delta.std(1, unbiased=False),
            (l.exp() * (l - lp)).sum(1),
            q[:, 0].exp() - p[:, 0].exp(),
            (lp.exp() - l.exp()).abs().sum(1) / 2,
            (lp.exp() * lp).sum(1).neg(),
        )

    h = y[ar(n), pos].double() - write
    gain = w["ln_f.weight"].double()
    contrast = unit(
        (w["ff_out.weight"][opts[:, 0]] - w["ff_out.weight"][opts[:, 1]]).double()
        * gain
    )
    spins = v.roll(19, -1)
    parallel = scale(contrast, dot(contrast, v))
    ortho = unit(spins - scale(contrast, dot(contrast, spins)))
    projected = parallel + scale(ortho, norm(v - parallel))
    frac = scale(v, radius(h) / radius(h)[other].clamp_min(1e-10))
    frac[0] = v[0]
    arms = [
        v,
        -v,
        0.25 * v,
        0.5 * v,
        0.001 * v,
        -0.001 * v,
        0.00025 * v,
        -0.00025 * v,
        frac,
        spins,
        projected,
        scale(ortho, norm(v)),
    ]
    arms += [v * 0.25 + v * 0.75, -0.25 * v, -0.5 * v]
    edit = stack(arms)
    ans = endpoint(w, b, y, pos, (edit - write).flatten(0, 1)).view_as(edit)
    scores = stack([compare(x) for x in ans.flatten(0, 1)]).view(len(arms), 2, n, -1)
    actual = scores[0, :, :, 0]
    fixed = stack([compare(x, r) for x in ans[0]])
    direct = stack([compare(base + a, r) for a in v])
    radial = stack([compare(base + a) for a in v])
    derivative = (scores[4, :, :, 0] - scores[5, :, :, 0]) / 0.002
    fine = (scores[6, :, :, 0] - scores[7, :, :, 0]) / 0.0005
    # A matched direct model retains lexical competition, but all downstream writes are fixed.
    err = norm(clean - ans[0, 0]) / (1 + norm(clean))
    same = norm(ans[12] - ans[0]) / (1 + norm(ans[0]))
    assert err.max() < 1e-4 and same.max() < 1e-4
    if b == 15:
        # Independent exact fixed-pair identity using the absolute RMS radius.
        a = (
            w["ff_out.weight"][opts[:, 0]] - w["ff_out.weight"][opts[:, 1]]
        ).double() * gain
        analytic = dot(a, v) / radius(base + v) + dot(a, base) * (
            radius(base + v).reciprocal() - 1 / r
        )
        close(analytic, radial[:, :, 2], 1e-7)
        assert (actual - radial[:, :, 0]).abs().max() < 0.001
    displacement = ans[0] - base
    induced = displacement - v
    interaction = join2(
        dot(v, induced),
        norm(displacement).square() - norm(v).square(),
        actual - radial[:, :, 0],
    )
    checks = {}
    if extensive:
        # Exact derivative of target log probability along a dose path, Simpson quadrature.
        slopes = []
        for a in (0.0, 0.25, 0.5, 0.75, 1.0):
            with t.enable_grad():
                u = T(a).expand(2, n).clone().requires_grad_()
                state = endpoint(w, b, y, pos, scale(v, u) - write)
                f = -ce(project(w, state), opts[:, 0].expand(2, -1))
                slopes.append(t.autograd.grad(f.sum(), u)[0].detach())
        integ = (
            slopes[0] + 4 * slopes[1] + 2 * slopes[2] + 4 * slopes[3] + slopes[4]
        ) / 12
        checks.update(integral=integ - actual, gradient=slopes[0] - derivative)
        derivative = slopes[0]
    # scale fitted on nomination families only. Other predictors need no outcome fitting.
    train = ar(n) < n // 2
    amp = norm(v)
    amp = amp * pool(amp[:, train], actual[:, train])
    forecast = stack(
        [amp, direct[:, :, 0], radial[:, :, 0], derivative, 2 * scores[3, :, :, 0]]
    )
    vote = (p[:, 0] > p[:, 1]) & (p[:, 0][other] > p[:, 1][other])
    noise = (scores[12, :, :, 0] - actual).abs().amax(0)
    supported = vote & (noise < 0.0002)
    sameLabel = (opts == opts[other]).all(1)
    pair = supported & supported[other] & ~train & sameLabel & (pos == pos[other])
    # rearrange self/other to [family, donor, recipient]
    matrix = stack([actual[:, ::2], actual.flip(0)[:, 1::2]]).permute(2, 1, 0)
    d = matrix.mean(2).diff(dim=1)[:, 0]
    a = matrix.mean(1).diff(dim=1)[:, 0]
    e = matrix.diff(dim=1).diff(dim=2).flatten()
    var = join2(d.abs(), a.abs(), e.abs(), a.abs() - d.abs())
    per = stack([abs(m - actual).mean(0) for m in forecast]).T
    sign = stack(
        [
            (actual.abs() * ((m * actual <= 0) & (actual.abs() > 0.001))).sum(0)
            for m in forecast
        ]
    ).T
    # Tighten support before inspecting effect direction. Match baseline difficulty and radius.
    match0 = ((p[:, 0] - p[other, 0]).abs() < 0.25) & (
        (radius(h) / radius(h)[other]).log().abs() < math.log(1.1)
    )
    matched = pair & match0 & match0[other]
    sham = (ans[12] - ans[0]).abs().amax(-1)
    assert sham.max() < 0.001
    tests = (matrix[:, :, 0] * matrix[:, :, 1] < 0) & (matrix.abs().amin(2) > 0.001)
    return dict(
        scores=scores.float(),
        prediction=forecast.float(),
        fixed=fixed.float(),
        direct=direct.float(),
        liveNorm=radial.float(),
        variation=var,
        interaction=interaction,
        actual=actual,
        ok=pair,
        matched=matched,
        difficulty=p[:, 0],
        boundaryRadius=radius(h),
        matrix=matrix,
        noise=noise,
        numerical=(fine - derivative).abs(),
        mae=per,
        wrong=sign,
        flips=tests,
        competent=vote,
        **checks,
    )


def crossing(w, b, y, pos, opts, lead, rest):
    terms = []
    for v in [lead, rest, lead + rest]:
        row = response(w, b, y, pos, opts, v)
        terms.append(row["scores"])
    clean = endpoint(w, b, y, pos, stack([lead * 0, -lead, -rest, -lead - rest]))
    idx = ar(len(pos))
    denom = radius(clean[0])
    nonlinear0 = []
    for den in [None, denom]:
        z = project(w, clean, den)
        add = z[1] + z[2] - z[0]
        q = ce(z, opts[:, 0].expand(4, -1))
        nonlinear0.append(
            join2(
                q[3] - q[2] - q[1] + q[0],
                ce(add, opts[:, 0]) - q[2] - q[1] + q[0],
                q[3] - ce(add, opts[:, 0]),
                (z[3] - add).std(-1),
            )
        )
    # Also add each component to the same joint lesion, in both donor orders.
    u = stack([lead, rest, lead + rest])
    inserts = cat([u, u[:, idx ^ 1]])
    restored = endpoint(w, b, y, pos, inserts - lead - rest)
    joint = stack(
        [probscore(w, x, opts)[2] - probscore(w, clean[-1], opts)[2] for x in restored]
    )
    return dict(arms=stack(terms), joint=joint, null=stack(nonlinear0))


def historical_peaks():
    for k in PEAK:
        if k not in req["dates"] or k + 1 not in step_index:
            publish(
                "missing" + str(k),
                dict(k=T(k)),
                dict(reason="missing original context"),
            )
            continue
        old = loadpart("crowd" + str(k))
        w = model(matrices(k))
        g = cleanobs(k + 1)
        seq, _, cnt, *_ = experience(k + 1, g)
        j = members[1]
        loc = stack(
            [
                t.bincount(p, minlength=98304).argmax()
                for p in (g("arg")[:, 1, j].long() & 131071)
            ]
        )
        mask = (g("arg")[:, 1, j].long() & 131071) == loc[:, None]
        assert t.equal(old["address"], j) and t.equal(mask & (j != 1408), old["cohort"])
        row = loc // 2048 + 48 * ar(2)
        pos = loc % 2048
        token = seq[row]
        target = token[ar(2), (pos + 1).clamp_max(2047)]
        opts = join2(target, target.flip(0))
        x = w["wte.weight"][token]
        for b in range(2):
            x, s, *_ = block(w, b, x, record=True)
        s = s[ar(2), pos][:, j].double() * old["cohort"]
        d = w[keys(1)[1]].T[j].double()
        leader = (s.abs() * norm(d)).masked_fill(~old["cohort"], -1).argmax(1)
        lead = s * (ar(len(j)) == leader[:, None])
        data = crossing(w, 1, x, pos, opts, lead @ d, (s - lead) @ d)
        ref = data["arms"][:, 0, 0, :, 0]
        discrepancy = (ref - old["arms"][[9, 10, 1], :, 0]).abs()
        assert discrepancy.max() < 0.001
        report(
            "peak" + str(k),
            data,
            "recipient",
            "same vector at both original peak sites",
            [1, 3, 4, 5],
            W=k,
            visible=(pos < 2047) & (cnt[row] > 0),
            sameLabel=target[0] == target[1],
            cost=ref,
            # [component, donor self/other, host, target own/other]
            bothLabels=data["arms"][:, 0, :, :, :2],
            matchedSite=(pos[0] == pos[1]),
            controlGap=discrepancy,
            commonLesion=data["joint"],
            additive=data["null"],
        )


def pairs_bank(n, pilot=False, challenge=False):
    # Each family contributes two contexts with one common contrast, same query position.
    people = (
        "artist baker captain driver editor farmer guard hunter judge lawyer mayor nurse officer painter pilot player poet reader rider sailor singer soldier student teacher worker writer chef clerk doctor owner dealer leader member partner police scientist actor father mother boy girl man woman child visitor guest customer operator employee brother sister manager director coach boss king friend stranger son daughter winner patient author speaker"
    ).split()
    lines = []
    for i, a in enumerate(people[:n]):
        first = (
            "At dawn"
            if pilot
            else "By night"
            if challenge
            else "Last week"
            if i < n // 2
            else "That day"
        )
        for cue in ["left", "right"]:
            lines.append(f"{first} on the {cue} the {a}")
    x, length = enc(lines)
    opts = T([[vocab[" is"], vocab[" are"]]] * len(x), I)
    return x, length - 1, opts


def senders(w, b, s, train, seed):
    j = members[b]
    d = w[keys(b)[1]].T[j].double()
    energy = s[:, j].double().abs() * norm(d)
    order = energy[train].mean(0).argsort(descending=True)
    sel = order[:32]
    loud = energy[:, sel].argmax(1)
    crowd = (s[:, j[sel]].double() * (ar(32) != loud[:, None])) @ d[sel]
    coh = div(
        norm(crowd).square(),
        31 * (energy[:, sel].square().sum(1) - energy[:, sel].amax(1).square()),
    )
    ordinary = perm(len(j), rng(619913 + b))[: (2 if small_run else 4)]
    low = order[-32:][perm(32, rng(seed + b))[: len(ordinary)]]
    controls = [sel, ordinary, low]
    for fixed in {5: [1319, 1338], 7: [439], 15: [1367]}.get(b, []):
        ix = t.where(j == fixed)[0]
        assert len(ix) == 1
        controls.append(ix)
    vectors = [s[:, j[g]].double() @ d[g] for g in controls]
    return vectors, coh, [j[g] for g in controls], energy.mean(1)


def prefix(w, x, b):
    y = w["wte.weight"][x]
    for layer in range(b + 1):
        y, s, h, *_ = block(w, layer, y, record=True)
    return y, s, h


def profile(w, k, n, deep=False, primary=False, pilot=False, challenge=False):
    x, pos, opts = pairs_bank(n, pilot, challenge)
    idx = ar(len(x))
    fit = idx < len(x) // 2
    z = w["wte.weight"][x]
    census = []
    groups = []
    data = {}
    summaries = []
    hist = []
    for b in range(16):
        z, s, h, *_ = block(w, b, z, record=True)
        vectors, coh, sets, power = senders(w, b, s[idx, pos], fit, 913)
        x0 = z[idx, pos].double()
        census.append(
            join2(coh, power, norm(x0), x0.abs().amax(-1), x0.abs().median(-1).values)
        )
        groups.append(sets[0])
        if not deep:
            continue
        for j, v in enumerate(vectors if primary else vectors[:1]):
            key = f"b{b}g{j}"
            if challenge:
                v = v * dict(sign=-1, power=2, counter=0.5, ordinary=1)[req["choice"]]
            q = response(
                w,
                b,
                z,
                pos,
                opts,
                v,
                extensive=primary and b in (1, 5, 7, 15) and j == 0,
            )
            for field in (
                "scores",
                "ok",
                "matched",
                "difficulty",
                "boundaryRadius",
                "prediction",
                "wrong",
                "noise",
                "numerical",
                "interaction",
                "fixed",
                "matrix",
                "integral",
                "gradient",
            ):
                if field in q:
                    value = q[field]
                    if field == "scores" and (challenge or not primary):
                        value = value[..., 0:3]
                    data[key + field] = value.float()
            data[key + "units"] = sets[j].int()
            use = q["ok"][::2]

            def paired_mean(a):
                return a.reshape(-1, 2, *a.shape[1:]).mean(1)[use]

            subset = q["matched"][::2]
            # Both transfers must beat the numerical floor. Keep nuisance and dose controls visible.
            placebos = q["scores"][[1, 8, 9, 10, 11], :, :, 0].double()
            matched_scores = q["mae"].reshape(-1, 2, 5).mean(1)[subset]
            costs = paired_mean(q["mae"])
            one = paired_mean(q["actual"][0])
            den = use.sum()
            med = one.abs().median() if len(one) else T(float("nan"))
            if j == 0:
                hist.append(join2(den, med, coh[~fit].nanmean()))
            summaries.append(
                dict(
                    b=b,
                    g=j,
                    n=den,
                    absMedian=med,
                    utility=q["matrix"][use].mean(0) if den else None,
                    average=one.mean() if len(one) else None,
                    flips=q["flips"][use].sum(),
                    matched=subset.sum(),
                    matchedFlips=q["flips"][subset].sum(),
                    matchedMAE=matched_scores.mean(0) if subset.any() else None,
                    matchedDose=placebos.reshape(5, 2, -1, 2)[:, :, subset].mean((2, 3))
                    if subset.any()
                    else None,
                    fitGain=stats_ci(costs[:, 3] - costs[:, 2]),
                    qualifiedSlope=(q["numerical"][:, q["ok"]] < 0.0002).sum(),
                    wrong=paired_mean(q["wrong"]).sum(0),
                    mae=stats_ci(costs),
                    variation=stats_ci(q["variation"][use]),
                    rate=len(sets[j]) / len(members[b]) if j == 1 else None,
                    gap=q["noise"].max(),
                    integralError=q["integral"].abs().max()
                    if "integral" in q
                    else None,
                    slopeError=q["gradient"].abs().max() if "gradient" in q else None,
                    # Order is target probability, variation, KL, contrast and centered logit magnitude.
                    readouts=q["scores"][0, 0, q["ok"]]
                    .double()
                    .mean(0)[[5, 6, 4, 2, 3]]
                    if den
                    else None,
                    partial=paired_mean(q["interaction"][0]).mean(0) if den else None,
                    derivativeGap=q["numerical"].median(),
                )
            )
    census = stack(census)
    data.update(
        census=census.float(),
        groups=stack(groups).int(),
        roles=stack(hist) if hist else T([]),
    )
    return data, dict(
        W=k,
        held=len(x) // 4,
        coherence=census[:, ~fit, 0].nanmean(1),
        summaries=summaries,
    )


def swap_ages(wts):
    # All eight combinations for each nearby comparison, plus complete rectangular long-age cells.
    tok, pos, o = pairs_bank(16 if small_run else 32)
    i = ar(len(tok))
    test = i >= len(tok) // 2
    days = sorted(wts)
    for b, j in [(1, 314), (5, 1319), (5, 1338), (7, 439), (15, 1367)]:
        assert allowed[b, j]
        cache = {}
        for k, w in wts.items():
            y, p, *_ = prefix(w, tok, b)
            v = p[i, pos, j, None].double() * w[keys(b)[1]][:, j]
            h = y.clone()
            h[i, pos] -= v.float()
            cache[k] = (h, v, y)
        values = []
        indices = []
        info = []
        local = []
        localization = []
        alignments = []
        paired = []
        for a in days:
            h, v0, clean = cache[a]
            selfEnd = endpoint(wts[a], b, h, pos, v0[None])[0]
            auth = endpoint(wts[a], b, clean, pos, v0[None] * 0)[0]
            assert (norm(selfEnd - auth) / (1 + norm(auth))).max() < 1e-4
            for s in days:
                if not (s == a or abs(a - s) <= 20 or a in AGES and s in AGES):
                    continue
                w = wts[s]
                base = endpoint(w, b, h, pos, v0[None] * 0)[0]
                _, lp, p = probscore(w, base, o)
                natural = endpoint(wts[a], b, h, pos, v0[None] * 0)[0]
                _, l0, p0 = probscore(wts[a], natural, o)
                kl = (l0.exp() * (l0 - lp)).sum(1)
                valid = (
                    (kl < 0.5)
                    & ((p - p0).abs().amax(1) < 1)
                    & (p[:, 0] > p[:, 1])
                    & (p0[:, 0] > p0[:, 1])
                    & test
                )
                send = [
                    k
                    for k in days
                    if k in (a, s)
                    or (k in AGES and a in AGES and s in AGES)
                    or (a == s and abs(k - a) <= 20)
                ]
                edits = stack([cache[k][1] for k in send])
                ends = endpoint(w, b, h, pos, edits)
                if s != a:
                    # Frozen state, identical message, only suffix changed. Retain a contrast per family.
                    baseline = endpoint(wts[a], b, h, pos, edits)
                for arm, (k, end0) in enumerate(zip(send, ends)):
                    _, _, after = probscore(w, end0, o)
                    d = after[:, 0] - p[:, 0]
                    if s != a:
                        ref = probscore(wts[a], baseline[arm], o)[2][:, 0] - p0[:, 0]
                        full = valid.view(-1, 2).all(1)
                        delta0 = (d - ref).view(-1, 2).mean(1)[full]
                        paired.append(
                            dict(
                                dates=[k, a, s],
                                family=stats_ci(delta0),
                                reversals=(
                                    (ref * d < 0)
                                    & (d.abs() > 0.001)
                                    & (ref.abs() > 0.001)
                                    & valid
                                ).sum(),
                            )
                        )
                        if k == a:
                            live_gap = d - ref
                            p_ref = ref + p0[:, 0]
                    indices.append([k, a, s])
                    values.append(join2(d, kl, p[:, 0], valid))
                    info.append(
                        [k, a, s, valid.sum(), d[valid].mean() if valid.any() else None]
                    )
                if 0 < abs(s - a) <= 20:
                    # A sensitivity analysis only. Align both the history and the message using
                    # a single orthogonal map fit on complete nomination prefixes at the two ages.
                    active = (~test)[:, None] & (ar(h.size(1)) <= pos[:, None])
                    lhs = h[active].double()
                    rhs = cache[s][0][active].double()
                    gram = lhs.T @ rhs
                    reg = (lhs.square().sum() + rhs.square().sum()) / (2 * 384)
                    left, _, right = t.linalg.svd(gram + reg * eye(384))
                    rotation = left @ right
                    aligned = (h.double() @ rotation).float()
                    responses = endpoint(
                        w, b, aligned, pos, stack([v0 * 0, v0 @ rotation])
                    )
                    _, al, ap = probscore(w, responses, o.expand(2, -1, -1))
                    admitted = (
                        valid
                        & ((l0.exp() * (l0 - al[0])).sum(1) < 0.5)
                        & ((ap[0] - p0).abs().amax(1) < 1)
                        & (ap[0, :, 0] > ap[0, :, 1])
                    )
                    alignedGap = (ap[1, :, 0] - ap[0, :, 0]) - (p_ref - p0[:, 0])
                    rows = join2(live_gap, alignedGap, kl)
                    mask = admitted.view(-1, 2).all(1)
                    alignments.append(
                        dict(
                            boundary=a,
                            suffix=s,
                            contrast=stats_ci(rows.view(-1, 2, 3).mean(1)[mask]),
                        )
                    )
                    for layer in range(b + 1, 16):
                        arms = []
                        for ws in [wts[a], w]:
                            t0 = h
                            for l in range(b + 1, layer):
                                t0 = block(ws, l, t0)
                            shift = block(ws, layer, t0) - t0
                            alt = endpoint(ws, b, h, pos, v0[None], (layer, shift))[0]
                            start = endpoint(ws, b, h, pos, v0[None] * 0)[0]
                            arms.append(
                                ce(project(ws, start), o[:, 0])
                                - ce(project(ws, alt), o[:, 0])
                            )
                        remaining = arms[1] - arms[0]
                        change = join2(
                            live_gap,
                            remaining,
                            live_gap - remaining,
                            live_gap.abs() - remaining.abs(),
                        )
                        localization.append(
                            dict(
                                boundary=a,
                                suffix=s,
                                layer=layer,
                                contrast=stats_ci(change.view(-1, 2, 4).mean(1)[full]),
                            )
                        )
                        local.append(
                            join2(
                                T(a).expand(len(i)),
                                T(s).expand(len(i)),
                                T(layer).expand(len(i)),
                                *arms,
                                valid,
                            )
                        )
        report(
            f"ages{b}u{j}",
            dict(
                values=stack(values),
                keys=T(indices, I),
                local=stack(local) if local else T([]),
            ),
            "recipient",
            "sender, boundary and suffix dates in order",
            [1, 3, 4, 5],
            block=b,
            unit=j,
            cells=info,
            coverage=stack(values)[:, :, 3].sum(),
            clamps=len(local),
            localization=localization,
            aligned=alignments,
            paired=paired,
        )
