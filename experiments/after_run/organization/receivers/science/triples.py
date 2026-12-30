"""Singles, pairs and unopened mixtures. No call evaluating 111 before the prediction packet."""


def mine():
    # New chronological lexical bank. No role based on later outcomes or prior holdout prompts.
    batches = []
    for k, i in step_index.items():
        tok = (
            t.frombuffer(
                bytearray(os.pread(inputs["stream"][0], 393216, 393216 * i)),
                dtype=t.int16,
            )
            .cuda()
            .long()
            .view(96, 2048)
            & 65535
        )
        batches.append(tok[ledger[i, :, 7] > 0])
    assert batches
    x = cat(batches)
    f = t.bincount(x.flatten(), minlength=50304)
    k, c = t.unique((x[:, :-1] * 50304 + x[:, 1:]).flatten(), return_counts=True)
    a, b = k // 50304, k % 50304
    banks = []
    pools = []
    for split in range(2):
        ok = (
            (a % 2 == split)
            & (b % 2 == split)
            & (a != b)
            & (a < 50278)
            & (b < 50278)
            & (c >= 5)
            & (f[a] >= 15)
        )
        ix = t.where(ok)[0]
        ix = ix[(c[ix].double() / f[a[ix]]).argsort(descending=True)]
        group = []
        for _ in range(64):
            assert len(ix) > 0
            pair = stack([a[ix[0]], b[ix[0]]])
            group.append(pair)
            ix = ix[~(t.isin(a[ix], pair) | t.isin(b[ix], pair))]
        group = stack(group)
        banks.append(group[f[group[:, 1]].argsort()].view(32, 2, 2))
        pool0 = t.where(
            (ar(len(f)) % 2 == split)
            & ~t.isin(ar(len(f)), group)
            & (f >= 2)
            & (ar(len(f)) < 50278)
        )[0]
        pools.append(pool0[perm(len(pool0), rng(6601 + split))[:2048]].reshape(32, 64))
    data = dict(lex=cat(banks), filler=cat(pools), frequency=f)
    report(
        "lexicon",
        data,
        "capacity",
        "new disjoint vocabulary halves",
        [2, 5],
        through=max(step_index),
        families=64,
    )
    return data


def cube(bank, n, variant=0):
    # 2 polarities × 8 cells. Donors reverse cues, leaving all query positions fixed.
    ids0 = ar(n) if mode == "pilot" else cat([ar(n // 2), 32 + ar(n // 2)])
    lex, fill = bank["lex"][ids0], bank["filler"][ids0]
    x = fill[:, None, None, :44].expand(n, 2, 8, -1).clone()
    pol = ar(2)[None, :, None]
    code = ar(8)
    # Bind a nonce key to a value. Retrieval differs from the repeated contiguous copy prefix.
    x[..., 0] = 50279
    x[..., 1] = fill[:, None, None, 45]
    x[..., 2] = vocab[" is"]
    x[..., 3] = t.where(
        code & 4 != 0, fill[:, None, None, 46] + pol * 0, fill[:, None, None, 48]
    )
    x[:, 1, :, 3] = t.where(code & 4 != 0, fill[:, None, 47], fill[:, None, 48])
    x[..., 15] = t.where(code & 2 != 0, fill[:, 49:51, None], fill[:, None, None, 51])
    x[..., 19] = t.where(code & 1 != 0, lex[:, :, 0, None], fill[:, None, None, 52])
    # Separate questions share the prefix. Test both generic and held layouts.
    x[..., 21:31] = x[..., 5:15].clone()
    if mode != "pilot":
        x[n // 2 :, ..., 21:23] = fill[n // 2 :, None, None, 53:55]
    x[..., 34] = fill[:, None, None, 45]
    x[..., 35] = vocab[" is"]
    if variant == 1:
        x[..., 32] = fill[:, None, None, 56]  # unrelated distractor
    if variant == 2:
        x[..., 3] = t.where(
            code & 4 != 0, fill[:, 49:51, None], fill[:, None, None, 48]
        )
    if variant == 3:
        x[..., 21:24] = fill[:, None, None, 57:60]
    choices = stack(
        [
            lex[:, :, 1],
            fill[:, 49:51],
            fill[:, 49:51] if variant == 2 else fill[:, 46:48],
        ]
    ).transpose(0, 1)
    return (
        x[..., :36],
        stack([choices, choices.flip(-1)]).transpose(0, 1),
        T([19, 30, 35], I),
    )


def cube_cache(w, tok, q, b):
    n, p, c, l = tok.shape
    y, s, h = prefix(w, tok.reshape(-1, l), b)
    ends = tail(w, b, y)[:, q].view(n, p, c, 3, 384)
    return y, s[:, q].view(n, p, c, 3, -1), h[:, q].view(n, p, c, 3, -1), ends


def cube_metric(w, y, o):
    opts = o[:, :, None].expand(-1, -1, y.shape[2], -1, -1)
    res = []
    for x, options in zip(
        y.reshape(-1, 384).split(256), opts.reshape(-1, 2).split(256)
    ):
        z = project(w, x.double())
        res.append(join2(margin(z, options), ce(z, options[:, 0])))
    return cat(res).reshape(*opts.shape)


def cube_shift(w, b, y, q, v):
    # support arbitrary arms [family,polarity,cell,query,channel]
    shift = v.reshape(-1, 3, 384)
    assert len(y) == len(shift)
    v0 = y.clone()
    v0[:, q] += shift.float()
    return cat(tail(w, b, x)[:, q] for x in v0.split(128)).view_as(v)


def scratch_cube(w, m, b, k, tok, q, o, g):
    # Only selected units' two readers and writer move. Keep the entire live suffix.
    if k not in req["restarts"]:
        return None
    a, d, r = keys(b)

    def gather(src):
        u, gate = src[a].chunk(2)
        return stack([u[g], gate[g], src[d].T[g]]).double()

    theta = gather(w)
    mm, vv = [
        gather({key: m[name + "/transformer." + key] for key in (a, d)})
        for name in ("m1", "m2")
    ]
    sl = tok[:, :, [1, 2, 4]].flatten(0, 2)
    y, p, h = prefix(w, sl, b)
    h = rms(h).double() * w[r]
    tt = ar(len(sl)) % 3
    target = o[..., 0].reshape(-1)

    def loss(par):
        u, gate, writer = par
        dy = (h @ u.T * nn.silu(h @ gate.T)) @ writer - (p[:, :, g].double() @ theta[2])
        out = tail(w, b, y + dy.float())[ar(len(y)), q[tt]]
        return ce(project(w, out.double()), target).view(len(tok), 2, 3).mean(1)

    with t.enable_grad():
        theta0 = theta.clone().requires_grad_()
        risk = loss(theta0)
        grads = stack(
            [
                t.autograd.grad(
                    risk[: len(tok) // 2, i].mean(), theta0, retain_graph=True
                )[0].detach()
                for i in range(3)
            ]
        )
    results = []
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        joint = grads[i] + grads[j]
        terms = stack([joint * 0, grads[i], grads[j], joint])
        for fixed in [False, True]:
            steps = stack(
                [
                    candidate_step(k, theta, mm, vv, grad, joint if fixed else None)
                    - theta
                    for grad in terms
                ]
            )
            offset = steps - steps[:1]
            z = stack([loss(theta + v) for v in steps])
            for matched_length in (False, True):
                firstA, firstB = z[1] - z[0], z[2] - z[0]
                lastA, lastB = z[3] - z[2], z[3] - z[1]
                if matched_length:
                    late = stack([steps[3] - steps[2], steps[3] - steps[1]])
                    early = offset[1:3]
                    lens = stack(
                        [early.flatten(1).norm(dim=1), late.flatten(1).norm(dim=1)]
                    )
                    goal = lens.min()
                    deltas = (
                        stack([early, late])
                        * (goal / lens.clamp_min(1e-20))[..., None, None, None]
                    )
                    firstA, firstB = [
                        loss(theta + steps[0] + v) - z[0] for v in deltas[0]
                    ]
                    lastA, lastB = [
                        loss(theta + steps[r] + v) - loss(theta + steps[r])
                        for v, r in zip(deltas[1], (2, 1))
                    ]
                results.append(stack([firstA, lastA, firstB, lastB]))
    return stack(results).view(3, 4, 4, len(tok), 3)


def prospective(k, m, bank):
    n = 32 if small_run else 64
    x, o, q = cube(bank, n)
    fit = ar(n) < n // 2
    w = model(m)
    b = 7
    y, z, h, end = cube_cache(w, x[:, :, [0, 1, 2, 4]], q, b)
    raw0 = cube_metric(w, end, o)
    single = T([1, 2, 3], I)
    ix = ar(3)
    pairs0 = T([[0, 1], [0, 2], [1, 2]], I)
    base = raw0[:, :, single, ix, 0]
    j = members[b]
    writer = w[keys(b)[1]].T[j].double()
    product = z[..., j].double()
    s = product[:, :, single, ix]
    strength = (s[fit, 0] - s[fit, 1]).abs().mean(0) * norm(writer)
    common = strength.amin(0).topk(4).indices
    used = t.isin(ar(len(j)), common)
    specialist = []
    for r in range(3):
        score0 = strength[r] - strength[ix != r].mean(0)
        alt = score0.masked_fill(used, -t.inf).topk(4).indices
        specialist.append(alt)
        used[alt] = True
    nuisance = stack(
        [
            strength[0],
            strength[1],
            strength[2],
            norm(writer),
            s[fit].abs().mean((0, 1, 2)),
            (s[fit] > 0).double().mean((0, 1, 2)),
        ]
    ).T
    distance = t.cdist(zscore(nuisance)[common], zscore(nuisance))
    matched = []
    for row in distance:
        a = row.masked_fill(used, t.inf).argmin()
        matched.append(a)
        used[a] = True
    matched = stack(matched)
    caliper = (zscore(nuisance)[common] - zscore(nuisance)[matched]).abs().amax()
    groups = [common, *specialist, matched]
    clean = y.view(n, 2, 4, *y.shape[1:])[:, :, single].flatten(0, 2)
    swaps = []
    for units in groups + [g[None] for g in common]:
        displacement = (
            product[:, :, single][:, :, :, :, units].flip(1)
            - product[:, :, single][:, :, :, :, units]
        ) @ writer[units]
        alt = cube_shift(w, b, clean, q, displacement)
        swaps.append(base - cube_metric(w, alt, o)[:, :, ix, ix, 0])
    swaps = stack(swaps)
    # Single-only restriction calibration. Keep exact same rank cut and matched dose on all mixtures.
    direction = unit(
        (s[fit, 0][:, :, common] - s[fit, 1][:, :, common]).mean((0, 1))
        @ writer[common]
    )

    def restrict(a):
        d0 = a[..., common] @ writer[common]
        return -scale(direction, dot(d0, direction))

    cut = restrict(product[:, :, single])
    ladder = T([1.0, 0.5, 0.25, 0.125, 0.0625])
    movement = []
    for level in ladder:
        new = cube_shift(w, b, clean, q, cut * level)
        movement.append(cube_metric(w, new, o)[:, :, ix, ix, 0] - base)
    movement = stack(movement)
    calibration = movement[:, fit].abs().amax((1, 2, 3)) <= 0.02
    pick = int(calibration.long().argmax())
    dose = ladder[pick]
    keeps = (movement[pick].abs() <= 0.02).all((1, 2)) & calibration.any()
    lock = "restriction" + str(k)
    report(
        lock,
        dict(arms=movement, selected=j[stack(groups)], cut=direction, dose=dose),
        "capacity",
        "locked before pairs",
        [2, 5],
        W=k,
        ladder=dose,
        calibrated=calibration.any(),
        survive=keeps[~fit].sum(),
    )
    _, p2, _, pairEnd = cube_cache(w, x[:, :, [3, 5, 6]], q, b)
    pairScores = cube_metric(w, pairEnd, o)
    mix = p2[..., j].double()
    pair = pairScores[:, :, pairs0, ix[:, None], 0]
    change = pair - base[..., None]
    competence = (base > 0.02).all((1, 2))
    pair_ok = (pair > 0.02).all((1, 2, 3))
    eq = (change.abs() <= 0.02).all((1, 2, 3))
    guess = base + change.sum(-1)
    worst = guess.amin(1).argmin(1)
    correction = (2 * s - mix[:, :, pairs0, ix[:, None]].sum(3)) @ writer
    signal = (s - product[:, :, 0]) @ writer
    # Suppressor score uses only pair-induced activation beyond singles, on discovery families.
    extra = mix[:, :, pairs0, ix[:, None]].mean(3) - s
    quiet = s[fit].abs().mean((0, 1, 2)) < s[fit].abs().mean((0, 1, 2)).median()
    opposing = (
        (extra[fit].abs().mean((0, 1, 2)) * norm(writer))
        .masked_fill(~quiet | used, -t.inf)
        .topk(4)
        .indices
    )
    overlap = projected_overlap(w, b, signal)
    pred = dict(
        overlap=overlap.float(),
        guess=guess,
        worst=worst,
        change=change,
        correction=correction.float(),
        control=signal.float(),
        selected=j[stack(groups + [opposing])],
        single=base,
        swap=swaps,
        restriction=movement,
        index=T(pick, I),
        gate=join2(competence, pair_ok, eq, keeps),
    )
    key = "pred" + str(k)
    report(
        key,
        pred,
        "capacity",
        "sealed before first triple call",
        [1, 2, 3, 4, 5],
        W=k,
        held=(~fit).sum(),
        nSingle=competence[~fit].sum(),
        matches=caliper,
        ladder=dose,
        calibrated=calibration.any(),
        predicted=guess[~fit].amin(1),
        which=worst[~fit],
        fail=guess[~fit].amin((1, 2)) < 0,
        equivalence=stats_ci(change[~fit].mean(1)),
        correction=cuda_digest(pred["correction"]),
    )
    assert (
        sha(Path(lock + ".bin").read_bytes())
        == json.loads(Path("note" + lock + ".json").read_bytes())["hash"]
    )
    commitment = sha(Path(key + ".bin").read_bytes())
    # No evaluation on a 111 input is reachable above this durable commit.
    y3, z3, _, end3 = cube_cache(w, x[:, :, 7:], q, b)
    real = cube_metric(w, end3, o)[:, :, 0, :, 0]
    raw3 = z3[:, :, 0][..., j].double()
    limited = dose * restrict(raw3)
    supp = raw3[..., opposing] @ writer[opposing]
    target = t.where((ix == worst[:, None])[:, None, :, None], correction, 0.0)
    substitute = signal.roll(1, 2)
    related = scale(unit(substitute), norm(target))
    unrelated = scale(unit((s[..., matched] @ writer[matched])), norm(target))
    random = scale(
        unit(t.randn(target.shape, device=dev, dtype=F, generator=rng(711))),
        norm(target),
    )
    arms = [
        target,
        target * 0,
        target.roll(21, -1),
        related,
        unrelated,
        random,
        limited,
        limited + target,
        -supp,
        -supp + scale(unit(target), dot(supp, unit(target))),
        -target,
        signal,
    ]
    # Rescue specificity compared on the same restricted host and on undamaged singles.
    arms.extend(
        [
            limited + v
            for v in [target.roll(21, -1), related, unrelated, random, -limited]
        ]
    )
    effects = []
    for v in arms:
        yy = cube_shift(w, b, y3, q, v[:, :, None])
        effects.append(cube_metric(w, yy, o)[:, :, 0, :, 0] - real)
    effects = stack(effects)
    assert effects[1].abs().max() < 0.001 and effects[-1].abs().max() < 0.001
    # Reuse exact doses. Require similar benefit on the isolated cue for the unrelated control.
    solo = []
    off = unit(direction.roll(13, -1))
    rotated = -scale(off, dot(product[:, :, single][..., common] @ writer[common], off))
    for inj in [target, related, unrelated, random]:
        changes = inj[:, :, None] * eye(3)[None, None, :, :, None]
        after = cube_shift(w, b, clean, q, dose * cut + changes)
        solo.append(cube_metric(w, after, o)[:, :, ix, ix, 0] - base)
    solo = stack(solo)
    rotatedEffect = (
        cube_metric(w, cube_shift(w, b, clean, q, dose * rotated), o)[:, :, ix, ix, 0]
        - base
    )
    controls = []
    for variant in (1, 2, 3):
        t0, o0, q0 = cube(bank, n, variant)
        alt = cube_cache(w, t0[:, :, 7:], q0, b)[-1]
        controls.append(cube_metric(w, alt, o0)[:, :, 0, :, 0])
    # Same target through actual softmax applied to additive pair logits.
    ep = pairEnd[:, :, pairs0, ix[:, None]].double()
    add = []
    for task in range(3):
        zs = project(w, end[:, :, single[task], task].double())
        combined = sum(project(w, ep[:, :, task, r]) for r in range(2)) - zs
        native = project(w, end3[:, :, 0, task].double())
        label = o[:, :, task, 0]
        add.append(
            join2(ce(combined, label), ce(native, label), (native - combined).std(-1))
        )
    credit = scratch_cube(w, m, b, k, x, q, o, j[common])
    both = (swaps[5:] > 0.02).all(2).all(-1).any(0)
    cohort = ~fit & competence & pair_ok & eq
    fail = real.amin(1) < 0
    forecast = guess.amin(1) < 0
    # Triangle inequality: two changes bounded by epsilon cannot reverse a margin above 2 epsilon.
    strong = (base > 0.04).all(1)
    assert not (forecast & strong & cohort[:, None]).any()
    unexpected = strong & fail & cohort[:, None]
    third = real - guess
    use = ar(n)
    rescue = effects.amin(2)[:, use, worst]
    better = (rescue[0] > 0.02) & (rescue[0] > rescue[1:6].amax(0) + 0.02)
    harm = t.zeros_like(fit)
    if credit is not None:
        for i, (a, r) in enumerate([(0, 1), (0, 2), (1, 2)]):
            harm |= (
                (credit[i, :, :2, :, a] < -0.001) & (credit[i, :, :2, :, r] > 0.001)
            ).all((0, 1))
            harm |= (
                (credit[i, :, 2:, :, r] < -0.001) & (credit[i, :, 2:, :, a] > 0.001)
            ).all((0, 1))
    validTask = guess.argmin(1)[use, worst]
    predictedHit = (real[use, validTask, worst] < 0) & forecast[use, worst]
    selective = (
        effects[0, use, validTask, worst] + real[use, validTask, worst] > 0
    ) & (
        effects[0].abs().masked_fill(ix == worst[:, None, None], 0).amax((1, 2)) < 0.02
    )
    equalUtility = ((solo[0] - solo[2]).abs() <= 0.02).all((1, 2))
    restrictedSafe = (rotatedEffect.abs() <= 0.02).all((1, 2))
    resource = (rescue[7] - rescue[6] > 0.02) & (
        rescue[7] > rescue[12:16].amax(0) + 0.02
    )
    success = (
        equalUtility
        & restrictedSafe
        & resource
        & cohort
        & keeps
        & both
        & (caliper <= 0.5)
        & better
        & harm
        & predictedHit
        & selective
    )
    report(
        "outcome" + str(k),
        dict(
            real=real,
            beyondPair=third,
            unexpected=unexpected,
            solo=solo,
            rotated=rotatedEffect,
            effects=effects,
            controls=stack(controls),
            additive=stack(add),
            credit=credit if credit is not None else T([]),
            harm=harm,
            joint=success,
        ),
        "capacity",
        "native and imposed interference",
        [1, 2, 3, 4, 5],
        W=k,
        readers=overlap[:, ~fit].mean((1, 2)),
        commitment=commitment,
        competent=competence[~fit].sum(),
        pairs=(competence & pair_ok & ~fit).sum(),
        equivalent=cohort.sum(),
        joint90=t.quantile(
            change[~fit].mean(1)[samples(n // 2)].mean(1), T([0.05, 0.95]), dim=0
        ),
        resource=(cohort & keeps & resource).sum(),
        unrelatedMatched=(equalUtility & cohort).sum(),
        predicted=forecast[cohort].sum(),
        actual=fail[cohort].sum(),
        strong=strong[cohort].sum(0),
        beyondBound=unexpected.sum(0),
        beyondMass=(third.abs() * unexpected[:, None]).sum((0, 1)),
        strongFamilies=t.where(unexpected.any(1))[0],
        difference=stats_ci(third[cohort].mean(1)),
        individual=stats_ci(swaps[:, ~fit].mean(2).transpose(0, 1)),
        hits=(forecast[cohort] & fail[cohort]).sum(),
        nonfailures=(~forecast[cohort] & ~fail[cohort]).sum(),
        heldError=stats_ci(abs(real - guess)[~fit].mean(1)),
        rescue=stats_ci(rescue.T[cohort]),
        singleSurvival=(cohort & keeps).sum(),
        members=(cohort & both).sum(),
        scratch=credit is not None,
        robustConflict=(cohort & harm).sum(),
        allGates=success.sum(),
        controlGap=caliper,
        quiet=stats_ci(effects[8:10, :, 0].transpose(0, 1)[~fit]),
        additive=stack(add)[:, ~fit].mean((1, 2)),
    )
