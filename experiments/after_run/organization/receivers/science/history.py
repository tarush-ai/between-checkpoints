"""Negative controls with the actual attention route held or restored."""


def routed(w, x, b, head, fn=None):
    h = pass_prefix(w, x, b)

    def hook(a, v):
        a = a.clone()
        v = v.clone()
        if fn:
            fn(a[:, head], v[:, head])
        return a, v

    y, z, a, v = explicit_heads(w, b, h, hook)
    return tail(w, b, mlp(w, b, y)[0]), a[:, head], v[:, head]


def pass_prefix(w, x, b):
    y = w["wte.weight"][x]
    for i in range(b):
        y = block(w, i, y)
    return y


def histories(w, k, bank):
    fill = bank["filler"]
    n = 32 if small_run else 64
    r = cat([ar(n // 2), ar(n // 2) + 32])
    f = fill[r]
    seq = f[:, :37].clone()
    seq[:, 25:] = seq[:, 1:13].clone()
    broken = seq.clone()
    broken[:, 25:] = f[:, 38:50]
    tok = cat([seq, broken, copybank["ids"]])
    opts = cat(
        [f[:, [13, 14]], f[:, [13, 14]], join2(copybank["target"], copybank["foil"])]
    ).long()
    # All interventions use the same B8 prefix.
    prior = pass_prefix(w, tok, 8)
    ys = []
    for setting in [{}, {9: 0}, {8: 5}, {9: 0, 8: 5}, {8: 0}, {8: 10}, {9: 2}]:
        z = prior
        for b in range(8, 16):
            z = block(w, b, z, head=setting.get(b))
        ys.append(z[:, -1])
    score = stack([margin(project(w, y.double()), opts) for y in ys])
    cost = score[0] - score
    interaction = cost[3] - cost[1] - cost[2]
    original = interaction[-32:-16] - interaction[-16:]
    novel = interaction[:n] - interaction[n : 2 * n]
    lag = []
    for l in [1, 2, 5, 20, 40]:
        if k - l not in req["observations"] or not visible[k - l : k + 1].all():
            continue
        g = cleanobs(k - l)
        D = targets(g) - g("copy_edit")
        j0 = D[3] - D[1] - D[0]
        j0 = j0[:16] - j0[16:]
        lag.append(
            stack(
                [
                    T(l),
                    abs(original - j0).mean(),
                    abs(original - j0.mean()).mean(),
                    abs(original - j0.roll(1)).mean(),
                    abs(novel[n // 2 :] - j0.mean()).mean(),
                    novel[n // 2 :].abs().mean(),
                ]
            )
        )

    # Transfer routing and payload separately at the same lag and position.
    def move(a, v):
        a[:n, -1] = a[n:, -1].clone()

    def payload(a, v):
        v[:n] = v[n:].clone()

    def start(a, v):
        v[:, 0] = v[:, 0].roll(1, 0)

    def stale(a, v):
        a[:n, -1, 13] = 0
        a[:n, -1] /= a[:n, -1].sum(1, True).clamp_min(1e-12)

    route = []
    for fn in [None, move, payload, start, stale]:
        z, a, v = routed(w, tok[: 2 * n], 9, 0, fn)
        route.append(
            join2(
                margin(project(w, z[:, -1].double()), opts[: 2 * n]),
                a[:, -1, 13],
                a[:, -1, 0],
                norm(v[:, 0]),
            )
        )
    # Equal-count repeated and separated breaks. Exchange only the stale memory, never the current token.
    variants = []
    for d in [4, 8, 16]:
        x = f[:, :1].expand(-1, 32).clone()
        x[:, 24 - d] = f[:, 1]
        x[:, 24] = f[:, 2]
        y = x.clone()
        y[:, 24 - d] = f[:, 2]
        y[:, 24] = f[:, 1]
        z = cat([x, y])
        z[:, 29] = f[:, 3].repeat(2)
        state = w["wte.weight"][z]
        acts = []
        for b in range(16):
            state, p, *_ = block(w, b, state, record=True)
            if b in [5, 15]:
                acts.append(p[:, [25, 28, 29, 31], 1319 if b == 5 else 1367])
        out = stack(acts)
        q = project(w, state[:, -1].double())
        diff = (out[:, :n] - out[:, n:]).double()

        def swap(a, v):
            v[:n, :25] = v[n:, :25].clone()

        patched = routed(w, z, 9, 0, swap)[0]
        shifted = project(w, patched[:n, -1].double())
        variants.append(
            join2(
                diff[0, :, 1],
                diff[1, :, 1],
                diff[0, :, 2],
                diff[1, :, 2],
                (q[:n] - q[n:]).std(1),
                (q[:n] - shifted).std(1),
            )
        )
    repeated = stack(variants)
    equal = (repeated[:, :, :2].abs() < 0.001).all(-1)
    report(
        "lists" + str(k),
        dict(
            cost=cost,
            route=stack(route),
            lag=stack(lag) if lag else T([]),
            breaks=repeated,
        ),
        "history",
        "M019 intact, broken, per-item and matched pooled lag",
        [1, 3, 4, 5],
        W=k,
        held=n // 2,
        lag=lag,
        damage=cost[:, n // 2 : n].mean(1),
        broken=cost[:, n + n // 2 : 2 * n].mean(1),
        payload=stack(route)[:, n // 2 : n].mean(1),
        matched=equal.sum(),
        after=summary_delta(repeated[:, :, 4][equal]),
    )


def grammar_visit(w, k, readers):
    nouns = "artist baker lawyer teacher driver farmer singer dancer soldier guard visitor pilot manager owner member worker judge writer doctor nurse officer captain actor student".split()
    prompts = []
    target = []
    for i, noun in enumerate(nouns):
        for noise in [
            "",
            " near the river",
            " near the young singers",
            " near the doctors and singers",
        ]:
            for plural in [False, True]:
                lead = (
                    ("The " + noun + ("s" if plural else ""))
                    if i < 12
                    else (
                        ("Several" if plural else "One")
                        + " "
                        + noun
                        + ("s" if plural else "")
                        + " called Zaro appeared. Zaro"
                    )
                )
                prompts.append(lead + noise)
                target.append(
                    [vocab[" are"], vocab[" is"]]
                    if plural
                    else [vocab[" is"], vocab[" are"]]
                )
    x, len0 = enc(prompts)
    q = len0 - 1
    idx = ar(len(x))
    o = T(target, I)
    fit = idx < len(x) // 2
    y = w["wte.weight"][x]
    heads = []
    cache = []
    for b in range(16):
        h, z, *_ = explicit_heads(w, b, y)
        value = z[idx, :, q, :]
        head = w[f"blocks.{b}.attn_out.weight"].view(384, 12, 32).permute(1, 2, 0)
        delta = t.einsum("nhi,hid->nhd", value[idx ^ 1] - value, head)
        heads.append(delta)
        cache.append((y, h))
        y = mlp(w, b, h)[0]
    final = y[idx, q].double()
    logits = project(w, final)
    baseline = margin(logits, o)
    hidden = rms(final) * w["ln_f.weight"]
    probe = unit(hidden[fit][::2].mean(0) - hidden[fit][1::2].mean(0))
    native = w["ff_out.weight"][o[0]].double()
    readers.append((k, native, hidden, probe))
    # Discovery-only direct rank. Score actual top sets with all later MLP and attention writes live.
    direct = stack(heads).permute(1, 0, 2, 3).flatten(1, 2)
    effects = dot(
        direct.double(),
        (w["ff_out.weight"][o[:, 1]] - w["ff_out.weight"][o[:, 0]]).double()[:, None],
    )
    rank = effects[fit].mean(0).argsort(descending=True)
    arms = []
    for chosen in [
        rank,
        rank[:1],
        rank[:2],
        rank[:3],
        rank[-3:],
        T([14 * 12 + 10], I),
        T([13 * 12 + 7], I),
    ]:
        y = w["wte.weight"][x]
        for b in range(16):
            h = explicit_heads(w, b, y)[0]
            h[idx, q] += heads[b][:, chosen[chosen // 12 == b] % 12].sum(1)
            y = mlp(w, b, h)[0]
        arms.append(baseline - margin(project(w, y[idx, q].double()), o))
    # Fixed vs live last MLP as a graded response to actual B14H10 displacement.
    y, h = cache[14]
    shift = heads[14][:, 10]
    graded = []
    for dose in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]:
        x0 = h.clone()
        x0[idx, q] += dose * shift
        out = mlp(w, 14, x0)[0]
        last = block(w, 15, out)[idx, q].double()
        frozen = block(w, 15, x0 + mlp(w, 14, h)[0] - h)[idx, q].double()
        graded.append(
            join2(
                margin(project(w, last), o),
                margin(project(w, frozen), o),
                margin(project(w, final + dose * shift, radius(final)), o),
                norm(last - final),
                norm(frozen - final),
            )
        )
    arms = stack(arms)
    graded = stack(graded)
    e = graded[:, :, 0] - graded[:, :, 1]
    error = e - (e[0] + T([0, 0.25, 0.5, 0.75, 1, 1.5])[:, None] * (e[4] - e[0]))
    report(
        "grammar" + str(k),
        dict(cost=arms, response=graded, rank=rank, base=baseline),
        "history",
        "M038 graded head sets and M044 clamp",
        [1, 3, 4, 5],
        W=k,
        ranking=rank[:3],
        clean=(baseline[~fit] > 0).view(-1, 4, 2).double().mean((0, 2)),
        damage=arms[:, ~fit].view(len(arms), -1, 4, 2).mean((1, 3)),
        heldDose=error[[1, 3, 5]][:, ~fit].abs().mean(1),
        fidelity=div(norm(arms[1:4, ~fit] - arms[0, ~fit]), norm(arms[0, ~fit])),
    )


def decoding(readers):
    rows = []
    for k, m, h, fit in readers:
        train = h[: len(h) // 2]
        test = h[len(h) // 2 :]
        label = 1 - 2 * (ar(len(test)) % 2)
        for age, w, _, probe in readers:
            for centered in (0, 1):
                y = test - centered * train.mean(0)
                acc = lambda v: freq((y @ v) * label > 0)
                rows.append(
                    stack(
                        [
                            T(k),
                            T(age),
                            T(centered),
                            acc(m[0] - m[1]),
                            acc(fit),
                            acc(w[0] - w[1]),
                            acc(probe),
                        ]
                    )
                )
    report(
        "decoders",
        dict(rows=stack(rows)),
        "history",
        "M040 dated native and refitted readers",
        [3, 4, 5],
        scores=stack(rows),
    )


def geometry_panel(w, k, prior0):
    # Keep raw channel numerator, median background, read sensitivity and near-miss controls.
    tok = hosts[reps, :1]
    label = hosts[reps, 1]
    y = w["wte.weight"][tok]
    rows0 = []
    current = []
    checks = []
    pairs = []
    for b in range(16):
        y, p, h, q, key, u, g = block(w, b, y, record=True)
        j = members[b]
        up = u[:, 0, j].double()
        gate = g[:, 0, j].double()
        s = p[:, 0, j].double()
        d = w[keys(b)[1]].T[j].double()
        raw0 = y[:, 0].abs().double()
        background = raw0.median(1).values
        counts0 = (raw0 > 1000 * background[:, None]).sum(0)
        rows0.append(
            join2(
                raw0.mean(0),
                background.mean().expand(384),
                counts0,
                w[keys(b)[2]].abs().double(),
            )
        )
        current.append(s.mean(0))
        # Match on actual values across the SiLU minimum, within unit and held group.
        left = (gate < -1.278465) & (fold[:, None] < 3)
        right = (gate > -1.278465) & (gate < 0) & (fold[:, None] >= 3)
        l = left.long().argmax(0)
        col = ar(len(j))
        gap = (nn.silu(gate) - nn.silu(gate[l, col])).abs() + (up - up[l, col]).abs()
        r = gap.masked_fill(~right, t.inf).argmin(0)
        ok = left.any(0) & right.any(0) & (gap[r, col] < 0.01)
        target = gap[r, col].masked_fill(~ok, t.inf).argsort()[:8]
        left0 = l[target]
        right0 = r[target]
        ai = cat([left0, right0])
        u0 = target.repeat(2)

        def effect(delta):
            base = y[ai, 0].double()
            shift = delta[:, None] * d[u0]
            v = tail(w, b, cat([base, base + shift]).float()[:, None])[:, 0].double()
            ans = ce(project(w, v), label[ai].repeat(2))
            return ans[: len(ai)] - ans[len(ai) :]

        delta = (nn.silu(gate[ai, u0] + 0.001) - nn.silu(gate[ai, u0])) * up[ai, u0]
        i2 = ai.roll(8)
        swap = nn.silu(gate[i2, u0]) * up[ai, u0] - s[ai, u0]
        double = nn.silu(gate[i2, u0]) * up[i2, u0] - s[ai, u0]
        checks.append(
            stack(
                [
                    effect(delta),
                    effect(swap),
                    effect(double),
                    effect(s[ai, u0] - s[ai, u0]),
                    delta,
                ]
            )
        )
        pairs.append(ok[target])
        if b in (1, 5, 7, 15):
            # Orthogonal change of basis on discovery columns, with exact inverse on the down map.
            pick = perm(len(j), rng(561 + b))[:64]
            train = s[fold < 3][:, pick]
            _, _, rot = t.linalg.svd(center(train), full_matrices=True)
            assert (
                (s[:, pick] @ rot.T) @ (rot @ d[pick]) - s[:, pick] @ d[pick]
            ).abs().max() < 1e-8
    product = cat(current)
    output = stack(rows0)
    flip = product * prior0 < 0 if prior0 is not None else None
    use = stack(pairs)
    result = stack(checks)
    report(
        "factor" + str(k),
        dict(
            channel=output.float(),
            activation=product.float(),
            effects=result,
            pairs=use,
        ),
        "factorization",
        "held opposite-branch matches and channel histories",
        [1, 3, 4, 5],
        W=k,
        supported=use.sum(1),
        signChange=flip.sum() if prior0 is not None else None,
        shift=summary_delta(result[:, 0, :8][use]),
        trio=output[:, axis],
        allChannels=output[:, :, 2].sum(1),
    )
    return product


def roots_panel(w, k, b):
    x = prefix(w, hosts[reps, :1], b)[2][:, 0].double()
    y = tensor_map(w, b, x)
    j = members[b][:1]
    J, _, _ = jac(w, b, x, j)
    sign = t.linalg.slogdet(J).sign
    nn0 = t.cdist(x, x)
    density = nn0.topk(5, largest=False).values[:, -1]
    out = t.cdist(y, y)
    pair = out / nn0.clamp_min(1e-9)
    lp = project(w, tail(w, b, y.float()[:, None])[:, 0].double()).log_softmax(1)
    labels = hosts[reps, 1]
    difficulty = -lp[:, labels].T
    tables = {}
    for orientation in [-1, 1]:
        idx = t.where((sign == orientation) & (fold >= 3))[0]
        n = 2 if small_run else 6
        idx = idx[perm(len(idx), rng(875 + k + b))[:n]]
        near = pair[idx].masked_fill(fold[None] >= 3, t.inf).argmin(1)
        distance = nn0[idx, near]
        cal = (nn0[idx] / distance[:, None] - 1).abs()
        densitygap = (density[None] / density[near, None] - 1).abs()
        task = (difficulty[idx] - difficulty[idx, near, None]).abs()
        possible = (
            (cal < 0.1)
            & (densitygap < 0.1)
            & (task < 0.25)
            & (ar(len(x)) != near[:, None])
            & (fold < 3)
        )
        control = (cal + densitygap + task).masked_fill(~possible, t.inf).argmin(1)
        live = possible.any(1)
        record = dict(attempted=len(idx), matched=live.sum())
        if live.any():
            pos = idx[live]
            target = x[pos]
            z = y[pos]
            tangent = t.linalg.svd(J[pos]).Vh[:, -1]
            options = []
            for alpha in [-1.0, 1.0, -0.25, 0.25]:
                stepcheck()
                options.append(
                    locate(
                        w,
                        b,
                        target,
                        z,
                        j,
                        target + scale(tangent, alpha * norm(target)),
                        36,
                    )
                )
            v, e = map(stack, zip(*options))
            alt = v[e.argmin(0), ar(len(pos))]
            sep = norm(alt - target)
            # Independent tensor contraction and FP32 closure.
            a, d, r = keys(b)
            u, g = (w[a].double() * w[r]).chunk(2)
            independent = (
                alt
                + (
                    (alt @ u.T / radius(alt)[:, None])
                    * nn.silu(alt @ g.T / radius(alt)[:, None])
                )
                @ w[d].double().T
            )
            closed = (
                (norm(independent - z) < 1e-9 * (1 + norm(z)))
                & (sep > 1e-4 * norm(target))
                & (t.linalg.cond(jac(w, b, alt, j)[0]) < 1e8)
            )
            closed &= norm(mlp(w, b, alt.float())[0] - z) < 1e-4 * (1 + norm(z))
            record.update(
                closed=closed.sum(),
                accessible=(closed & (norm(alt - x[near[live]]) < 0.1 * sep)).sum(),
                separation=sep,
                contraction=pair[pos, near[live]],
                control=pair[pos, control[live]],
                utility=difficulty[pos, near[live]] - difficulty[pos, control[live]],
            )
        tables[str(orientation)] = record
    report(
        f"roots{k}b{b}",
        dict(sign=sign, density=density),
        "reachability",
        "within-layer natural matches first",
        [3, 5],
        W=k,
        b=b,
        positive=(sign > 0).sum(),
        negative=(sign < 0).sum(),
        bySign=tables,
    )
