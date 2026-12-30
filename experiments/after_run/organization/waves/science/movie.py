def observe_movie(w):
    x = w["wte.weight"][hosts]
    for i in range(16):
        x, p, h, *_ = block(w, i, x, record=True)
    return h[:, 0].double(), x[:, 0].double(), p[:, 0, U].double()


def movie_row(w, prior=None, sd0=None):
    h, y, product = observe_movie(w)
    j = T([U], I)
    a, b, d = rows(w, 15, j)
    d = d[0]
    xx = h[reps]
    J, G, D = jac(w, 15, xx, j)
    det = 1 + G[:, 0] @ d
    val = scale(d, product)
    base = ce(project(w, y), hosts[:, 1])
    zero = ce(project(w, y - val), hosts[:, 1]) - base
    sd = (xx[fold < 3] @ unit(d)).std() if sd0 is None else sd0
    outcomes = []
    for magnitude in [T(0.1), T(1.0), sd / 32, sd / 2]:
        for sign in (-1, 1):
            x = h + unit(d) * sign * magnitude
            v = tensor_map(w, 15, x)
            outcomes.append(
                panelmap["groups"] @ (ce(project(w, v), hosts[:, 1]) - base)
            )
    logdet = t.linalg.slogdet(J)
    geometry0 = join2(
        det,
        logdet.sign,
        logdet.logabsdet,
        J.diagonal(dim1=1, dim2=2).sum(1),
        t.linalg.svdvals(J)[:, -1],
        panelmap["groups"] @ zero,
        product[reps] * norm(d),
    )
    table = dict(full=geometry0, dose=stack(outcomes), sd=sd)
    if prior is not None:
        w0, x0 = prior
        cols = []
        f, g, r = keys(15)
        d0 = w0[g][:, U].double()
        for xin, loc, gain in itertools.product([0, 1], repeat=3):
            wx = dict(w0)
            if loc:
                wx[f], wx[g] = w[f], w[g]
            if gain:
                wx[r] = w[r]
            xx0 = [x0, xx][xin]
            u0, v0, d1 = rows(wx, 15, j)
            coeff = tile(t, xx0, u0, v0, d1, j, allowed, 15)
            amount = coeff["base"] * d1
            unit0 = unit(d0)
            task = w0["ff_out.weight"][hosts[reps, 1]].double()
            cols.append(
                join2(
                    coeff["det"][:, 0],
                    coeff["base"][:, 0] * norm(d1[0]),
                    amount @ unit0,
                    norm(amount),
                    dot(amount, unit(task)),
                )
            )
        table["swap"] = stack(cols)
    else:
        table["swap"] = t.zeros((8, 97, 5), dtype=F, device=dev)
    cache = {a: w[a].detach().clone() for a in (*keys(15), "ff_out.weight")}
    return table, (cache, xx.clone())


def release_movie(k, rows0):
    fixed = loadpart("trajectory")["case"][reps]
    assert fixed.sum() == 3
    pairs = t.where(fixed)[0]
    if k == 22320:
        assert t.equal(rows0[0]["full"][:, 0] < 0, fixed)
    ctrl = t.where(~fixed)[0]
    ordered = cat([pairs, ctrl[perm(len(ctrl), rng(139))]])
    v = stackmap(rows0)
    full = v["full"][:, ordered]
    determinant = full[:, :, 0]
    stable = determinant.abs() > 1e-7
    change = (determinant[1:] * determinant[:-1] < 0) & stable[1:] & stable[:-1]
    cells = v["swap"][1:, :, ordered, 0]
    old, full1 = cells[:, 0], cells[:, 7]
    a, b0 = cells[:, 4], cells[:, 2]
    valid = (cells.abs() > 1e-7).all(1)
    crossed = (old * full1 < 0) & valid
    have = 2 * (old * a < 0).long() + (old * b0 < 0).long()
    reasons = stack([((have == i) & crossed).sum(0) for i in range(4)])
    # Compare each operand when inserted first and last, including gain.
    first = cells[:, [4, 2, 1]] - old[:, None]
    last = full1[:, None] - cells[:, [3, 5, 6]]
    report(
        "film" + str(k),
        dict(**v, order=ordered),
        "WAVE-05",
        "every verified step",
        [3, 4, 5, 6],
        W=k,
        visits=len(full),
        focal=full[:, :3][:, :, [0, 1, 4, 5]],
        swaps=v["swap"][1:, :, pairs, 0],
        crossingReasons=reasons[:, :3],
        unknown=(~valid[:, :3]).sum(0),
        orderReversal=((first * last < 0) & valid[:, None]).sum(0)[:, :3],
        hidden=(change.sum(0) - (determinant[0] * determinant[-1] < 0).long())[:3],
        entries=change.sum(0)[:3],
        other=change[:, 3:].sum(),
        lost=(change.sum(0) > 1).sum(),
        precision=(~stable).sum(),
        loss=summary_delta(full[:, :, 5]),
        stress=temporal(full[:, :, 5], 0.001),
    )


def parent_bridge(k, root, actual, obs):
    # Additional population outcome on the first exit update, after both verified trajectories.
    w = model(root)
    assert abs(rates[k] - obs["lr"]) < 1e-10
    changes = []
    swaps = []
    for (b, h, _, y), (b1, h1, _, _) in zip(layers(w), layers(actual)):
        assert b == b1
        j = members[b]
        a, d, g = keys(b)
        p = [a, d]

        def calculate(v):
            return {
                n: candidate_step(
                    k,
                    w[n],
                    root["m1/transformer." + n],
                    root["m2/transformer." + n],
                    obs["grad"][n] * obs["clip"] * v,
                )
                for n in p
            }

        def output(weights0, x, l):
            u, v = weights0[a].chunk(2)
            D = weights0[d].double().T[j]
            state = tile(
                t,
                x[reps, 0].double(),
                u[j].double() * l,
                v[j].double() * l,
                D,
                j,
                allowed,
                b,
            )
            return join2(state["base"].mean(0) * norm(D), state["det"].mean(0))

        before = output(w, h, w[g])
        local0 = output(actual, h, w[g]) - before
        carry = output(calculate(0), h, w[g]) - before
        full = output(calculate(1), h, w[g]) - before
        change = full - carry
        incoming = output(w, h1, w[g]) - before
        context = output(w, h1, actual[g]) - before
        total = output(actual, h1, actual[g]) - before
        changes.append(
            join2(
                local0,
                carry,
                change,
                change,
                change,
                change,
                change,
                (full - local0).abs(),
            )
        )
        swaps.append(join2(incoming, context - incoming, total - context, total))
    changes = cat(changes)
    swaps = cat(swaps)
    nulls(
        dict(
            changes=changes,
            swaps=swaps,
            address=ids,
            support=changes.isfinite().all((1, 2)),
        )
    )
