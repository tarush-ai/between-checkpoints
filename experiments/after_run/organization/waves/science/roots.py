def tensor_map(w, b, x):
    a, d, g = keys(b)
    u, v = nn.linear(rms(x) * w[g].to(x), w[a].to(x)).chunk(2, -1)
    return x + nn.linear(u * nn.silu(v), w[d].to(x))


def locate(w, b, x, y, d, start, iterations):
    # Trust-region continuation from a displaced target toward exact closure.
    # Keep the best nontrivial failed candidate even if a later step returns to x.
    v = start.clone()
    best = v.clone()
    distance = norm(x)
    besterr = norm(tensor_map(w, b, best) - y)
    seed = tensor_map(w, b, start)
    size = 0.4 * distance
    for ii in range(iterations):
        target = y + (seed - y) * max(0.0, 1 - (ii + 1) / (iterations * 0.4))
        f = tensor_map(w, b, v)
        J, _, _ = jac(w, b, v, d)
        dx, info = t.linalg.solve_ex(J, (target - f).unsqueeze(-1))
        dx = dx.squeeze(-1).nan_to_num()
        a = v + scale(unit(dx), t.minimum(norm(dx), size))
        after = tensor_map(w, b, a)
        accepted = (
            (info == 0)
            & (norm(after - target) < norm(f - target))
            & (norm(a - x) > 1e-5 * distance)
        )
        size = t.minimum(distance * 2, t.where(accepted, size * 1.3, size * 0.45))
        v = t.where(accepted[:, None], a, v)
        change = (norm(after - y) < besterr) & (norm(a - x) > 1e-5 * distance)
        best = t.where(change[:, None], a, best)
        besterr = t.where(change, norm(after - y), besterr)
    return best, besterr


def collisions(w, k, b, limit, probe=False):
    tkn = hosts[reps, :1]
    x = w["wte.weight"][tkn]
    for l in range(b + 1):
        x, z, h, *_ = block(w, l, x, record=True)
    bank = h[:, 0].double()
    j = T([1367], I) if b == 15 else members[b][:1]
    J, H, D = jac(w, b, bank, j)
    sig = t.linalg.svdvals(J)
    signs = t.linalg.slogdet(J).sign
    mask = (signs == (-1 if b == 15 else 1)) & (sig[:, -1] > 1e-7)
    ix = t.where(mask)[0]
    ix = ix[perm(len(ix), rng(k + b))[:limit]]
    if len(ix) == 0:
        publish(
            "miss" + str(k) + "b" + str(b),
            dict(n=T(0, I)),
            dict(wave="WAVE-08", W=k, b=b, reason="no supported target"),
        )
        return
    x = bank[ix]
    y = tensor_map(w, b, x)
    j0 = J[ix]
    inv = t.linalg.solve(j0.mT, D[:, 0].expand(len(x), 384)[..., None]).squeeze(-1)
    tangent = unit(t.linalg.solve(j0, inv[..., None]).squeeze(-1))
    spectral = t.linalg.svd(j0, full_matrices=False).Vh[:, -1]
    seeds = []
    for direction in (tangent, spectral, unit(x)):
        for mag in (0.4,) if probe else (0.1, 0.8, 2.0):
            for sign in [-1, 1]:
                stepcheck()
                v, e = locate(
                    w,
                    b,
                    x,
                    y,
                    j,
                    x + scale(direction, norm(x) * sign * mag),
                    12 if probe else 45,
                )
                seeds.append((v, e))
    v, e = map(stack, zip(*seeds))
    alt = v[e.argmin(0), ar(len(x))]
    sep = norm(alt - x)

    # Independent row equations, matrix convention [unit,channel].
    def independent(x0):
        a, d, g = keys(b)
        U1, G1 = (w[a].double() * w[g]).chunk(2)
        u = x0 @ U1.T / radius(x0)[:, None]
        z = x0 @ G1.T / radius(x0)[:, None]
        return x0 + (u * z * z.sigmoid()) @ w[d].double().T

    err = norm(independent(alt) - independent(x))
    err32 = norm(mlp(w, b, alt.float())[0] - mlp(w, b, x.float())[0])
    condition = t.linalg.cond(jac(w, b, alt, j)[0])
    closed = (
        (err <= 1e-9 * (1 + norm(y)))
        & (sep > 1e-4 * norm(x))
        & (condition < 1e8)
        & (err32 < 1e-4 * (1 + norm(y)))
    )
    # Held natural nearest motifs, conditional on task, raw distance and training-fold density.
    train = bank[fold < 3]
    cov = center(train).T @ center(train) / len(train)
    M = t.linalg.cholesky(cov + eye(384) * cov.trace().clamp_min(1e-6) / 3840)
    whiten = lambda z: t.linalg.solve_triangular(
        M, (z - train.mean(0)).T, upper=False
    ).T
    density = t.cdist(whiten(bank), whiten(train)).topk(3, largest=False).values[:, -1]
    distances = t.cdist(x, bank)
    exclude = (ix[:, None] == ar(97)) | (fold < 3)[None]
    near = t.cdist(whiten(alt), whiten(bank)).masked_fill(exclude, t.inf).argmin(1)
    idx = ar(len(ix))
    gap = (distances - distances[idx, near, None]).abs() / distances[
        idx, near, None
    ].clamp_min(1e-8)
    densitygap = (density[None] - density[near, None]).abs() / density[
        near, None
    ].clamp_min(1e-8)
    # Keep the task constant by scoring every counterfactual on the origin's successor.
    # Match baseline difficulty too, on the original task applied to each potential donor.
    baseline = project(
        w, tail(w, b, tensor_map(w, b, bank).float()[:, None])[:, 0]
    ).double()
    byTarget = baseline.logsumexp(1)[None] - baseline[:, hosts[reps[ix], 1]].T
    taskgap = (byTarget - byTarget[idx, near, None]).abs()
    control = (
        (gap + densitygap + taskgap)
        .masked_fill(exclude | (ar(97) == near[:, None]), t.inf)
        .argmin(1)
    )
    support = (
        (gap[idx, control] < 0.1)
        & (densitygap[idx, control] < 0.1)
        & (taskgap[idx, control] < 0.25)
    )
    clean = tail(w, b, y.float()[:, None])[:, 0]
    z0 = project(w, clean).double()
    labels = hosts[reps[ix], 1]
    views = []
    for input0 in [alt, bank[near], bank[control], x - scale(tangent, sep)]:
        out = tensor_map(w, b, input0)
        r = tail(w, b, out.float()[:, None])[:, 0]
        z = project(w, r).double()
        views.append(
            join2(
                norm(input0 - x),
                norm(rms(input0) - rms(x)),
                norm(whiten(input0) - whiten(x)),
                norm(out - y),
                (z - z0).std(1),
                damage(z, z0, labels),
                norm(input0 - alt),
            )
        )
    result = stack(views)
    report(
        f"roots{k}b{b}",
        dict(
            indices=ix,
            errors=e,
            closure=err,
            fp32=err32,
            separation=sep,
            closed=closed,
            condition=condition,
            difficulty=taskgap[idx, control],
            controls=control,
            near=near,
            valid=support,
            views=result.float(),
        ),
        "WAVE-08",
        "manufactured root, nearest observed and matched comparator",
        [3, 5],
        W=k,
        b=b,
        total=len(ix),
        negative=(signs < 0).sum(),
        passed=closed.sum(),
        best=err.min(),
        fp32=quant(err32),
        separation=quant(sep),
        comparable=support.sum(),
        loss=summary_delta((result[1, :, 5] - result[2, :, 5])[support & closed]),
        difficulty=quant(taskgap[idx, control]),
        accessible=(closed & support & (result[1, :, 6] < 0.1 * sep)).sum(),
        distance=quant(result.transpose(0, 1)),
    )
