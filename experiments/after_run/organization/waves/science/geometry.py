"""Grouped response rather than deletion of the clean write."""


def jac(w, b, x, j):
    a, d, r = keys(b)
    U0, G0 = (w[a].double() * w[r]).chunk(2)
    D = w[d].double()
    rr = radius(x)[:, None]
    u, g = x @ U0.T / rr, x @ G0.T / rr
    p = g.sigmoid()
    up = g * p
    gate = u * p * (1 + g * (1 - p))
    J = eye(384) + ((D * up[:, None]) @ U0 + (D * gate[:, None]) @ G0) / rr[:, :, None]
    J -= (
        ((up * u + gate * g) @ D.T)[:, :, None]
        * x[:, None]
        / (384 * rr.square()[:, :, None])
    )
    A = (up[:, j, None] * U0[j] + gate[:, j, None] * G0[j]) / rr[:, :, None]
    H = A - (up * u + gate * g)[:, j, None] * x[:, None] / (
        384 * rr.square()[:, :, None]
    )
    return J, H, D[:, j]


def factors(w, b, x, j, check0=False):
    assert allowed[b, j].all()
    J, H, D = jac(w, b, x, j)
    inv, info = t.linalg.inv_ex(J)
    residual = (J @ inv - eye(384)).norm(dim=(1, 2))
    cond = J.norm(dim=(1, 2)) * inv.norm(dim=(1, 2))
    M = eye(len(j)) - H @ (inv @ D)
    sign, log = t.linalg.slogdet(J)
    ratio = t.linalg.det(M)
    gate = (cond < 1e9) & (residual < 1e-7) & (info == 0) & (sign != 0)
    if check0 or not gate.all():
        exact, ld = t.linalg.slogdet(J - D @ H)
        direct = exact * sign * (ld - log).exp()
        gate &= (direct - ratio).abs() < 1e-6 * (1 + direct.abs())
    singleton = M.diagonal(dim1=1, dim2=2)
    off = M[:, 0, 1] * M[:, 1, 0]
    cross = singleton[:, 0] * singleton[:, 1] - off
    return join2(
        sign,
        singleton[:, 0],
        singleton[:, 1],
        off,
        cross,
        ratio,
        cond,
        residual,
        gate.double(),
    ), M


def matched_groups(w, b, h, n, j):
    candidates = members[b]
    ref = t.searchsorted(candidates, j)
    U0, G0, D = rows(w, b, candidates)
    z = n[fold < 3][:, candidates].double()
    x = h[fold < 3].double()
    L = tile(t, x, U0, G0, D, candidates, allowed, b)
    proj = w["ff_out.weight"][hosts[reps[fold < 3], 1]].double()
    m = join2(
        norm(U0),
        norm(G0),
        norm(D),
        z.abs().mean(0),
        (z.abs() > z.abs().median()).double().mean(0),
        (unit(D) @ unit(D[ref]).T).abs().mean(1),
        norm(D[:, axis]),
        (L["det"] - 1).abs().mean(0),
        rms0(proj @ D.T),
    )
    # Match without replacement, avoiding degeneracy in the small determinant.
    d0 = t.cdist(zscore(m).nan_to_num()[ref], zscore(m).nan_to_num())
    used = t.isin(candidates, j)
    rows0 = []
    gaps = []
    for _ in range(10):
        indices = []
        for d1 in d0:
            pick = d1.masked_fill(used, t.inf).argmin()
            used[pick] = True
            indices.append(pick)
        ii = stack(indices)
        rows0.append(candidates[ii])
        gaps.append(d0[ar(len(j)), ii])
    return stack(rows0), stack(gaps)


def crossed_states(old, new, b, j):
    # Eight input x weight x gain combinations, one fixed task projection.
    w, h = old
    w1, h1 = new
    rows0 = []
    task = unit(w["ff_out.weight"][hosts[reps, 1]].double())
    d = w[keys(b)[1]].T[j].double()
    u, g, v = keys(b)
    for inp, loc, gain in itertools.product([0, 1], repeat=3):
        z = dict(w)
        if loc:
            z[u], z[g] = w1[u], w1[g]
        if gain:
            z[v] = w1[v]
        x = [h, h1][inp]
        A, B0, D = rows(z, b, j)
        value = (rms(x) @ A.T) * nn.silu(rms(x) @ B0.T)
        vectors = value @ D
        s = join2(
            value @ norm(D),
            dot(vectors, unit(d.sum(0))),
            norm(vectors),
            dot(vectors, task),
        )
        f, _ = factors(z, b, x, j, True)
        rows0.append(t.cat([s, f], 1))
    return stack(rows0)


def correction(k, w, prev=None, probe=False, layer=5):
    j = T([1319, 1338, 449, 565], I) if layer == 5 else frame()["random"][layer, :4]
    tkn = hosts[reps, :1]
    x = w["wte.weight"][tkn]
    for b in range(4):
        x, p, h, *_ = block(w, b, x, record=True)
    base = x.clone()
    post = (x - h)[:, 0].double()
    clean = block(w, 4, x)
    for b in range(5, layer):
        clean = block(w, b, clean)
    y, n, h, *_ = block(w, layer, clean, record=True)
    x = h[:, 0].double()
    n = n[:, 0]
    geo, M = factors(w, layer, x, j, True)
    peers, gaps = matched_groups(w, layer, x, n, j)
    idx = ar(len(x))
    label = hosts[reps, 1]
    # Orthogonal B3 deviation from the training-fold mean trio direction.
    ax = unit(post[fold < 3].mean(0) * trio)
    source = (post - post[fold < 3].mean(0)) * trio
    source -= scale(ax, source @ ax)
    direction = unit(source)
    sd = rms0(norm(source[fold < 3])).clamp_min(0.0001)
    orig = direction * 0.1
    transverse = unit(
        direction.roll(7, -1) - scale(direction, dot(direction.roll(7, -1), direction))
    )
    d = w[keys(3)[1]].T.double()
    split0 = members[3][::2]
    projection = p[:, 0, split0].double() @ d[split0]
    x0 = base[:, 0].double()
    reflected = scale(unit(x0 + orig), norm(x0)) - x0
    arms = dict(
        main=orig,
        negative=-orig,
        scaled=direction * sd / 32,
        transverse=0.1 * transverse,
        radial=0.1 * unit(x0),
        sameRadius=reflected,
        splitA=0.1 * unit(projection),
        splitB=0.1 * unit(post - projection),
    )
    z0 = tail(w, layer, y)[:, 0]
    designated = loadpart("base19620")["exception"][reps]
    assert designated.sum() == 1
    missing = designated.long().argmax()
    target = (post[(fold < 3) & ~designated].mean(0) - post[missing]) * trio
    arms["reciprocal"] = t.where((idx == missing)[:, None], target, -target)
    allgroups = [
        j[list(q)] for n0 in range(1, 5) for q in itertools.combinations(range(4), n0)
    ]
    peer_geo = stack(
        [factors(w, layer, x, pair)[0] for pair in peers[: 2 if probe else 8]]
    )
    allgroups += list(peers[: 2 if probe else 8])
    allgroups += list(peers[: 2 if probe else 8, :2])
    down = w[keys(layer)[1]].T.double()
    zbase = project(w, z0).double()
    task = ce(zbase, label)
    rows0 = []
    null = []
    for key0, dose in arms.items():
        xx = (x0 + dose).float()[:, None]
        for b in range(4, layer):
            xx = block(w, b, xx)
        out, nn0, h1, *_ = block(w, layer, xx, record=True)
        delta = (nn0[:, 0] - n).double()
        responses = [out[:, 0].double()]
        for g in allgroups:
            responses.append(responses[0] - delta[:, g] @ down[g])
        # Free, quartet-clamped, selectively restored and zeroed with the same B3 dose.
        responses.extend(
            [
                responses[15] + delta[:, j[:2]] @ down[j[:2]],
                responses[15] + delta[:, j] @ down[j],
                responses[0] - nn0[:, 0, j].double() @ down[j],
            ]
        )
        outputs = []
        for group in stack(responses).split(6):
            v = group.float().flatten(0, 1)[:, None]
            for l in range(layer + 1, 16):
                v, prod, hh, *_ = block(w, l, v, record=True)
            end = v[:, 0]
            outputs.append(
                (
                    end.reshape(-1, 97, 384),
                    prod[:, 0, U].reshape(-1, 97),
                    hh[:, 0, axis].reshape(-1, 97, 3),
                )
            )
        last, signal, tr = map(cat, zip(*outputs))
        cost = stack([ce(project(w, part).double(), label) - task for part in last])
        joint = nonlinear(w, last[[0, 1, 2, 5]], label)
        null.append(joint)
        rows0.append(join2(cost, signal, norm(tr.double()), norm(last - z0)))
    effects = stack(rows0)
    # Predict on held types from the training types, comparing nested geometry.
    rescue = effects[0, 5, :, 0] - effects[0, 0, :, 0]
    masks = (geo[:, -1] > 0) & rescue.isfinite()
    scores = []
    for subset in [[1, 2], [1, 2, 3], [1, 2, 3, 5]]:
        xx = cat([T([1.0]).expand(1, len(x)), geo[:, subset].T]).T
        valid = masks & (fold < 3)
        bb = ridge(xx[valid].T @ xx[valid], xx[valid].T @ rescue[valid, None])
        val = masks & (fold >= 3)
        scores.append((xx[val] @ bb[:, 0] - rescue[val]).abs().mean())
    record = dict(
        geo=geo,
        peerFactors=peer_geo.float(),
        groups=j,
        peers=peers,
        gap=gaps.float(),
        effects=effects.float(),
        null=stack(null).float(),
    )
    peerN = len(peer_geo)
    peer_rescue = effects[0, 16 + peerN : 16 + 2 * peerN, :, 0] - effects[0, 0, :, 0]
    supported = (
        (peer_geo[:, :, 4] > 0)
        & (peer_geo[:, :, -1] > 0)
        & (fold >= 3)[None]
        & (gaps[:peerN, :2].amax(1) < 1.5)[:, None]
    )
    excess = (rescue[None] - peer_rescue)[supported]
    summary = {}
    if prev is not None:
        cross = crossed_states(prev, (w, x), layer, j)
        record["cross"] = cross.float()
        # Input, local parameters and gain can each arrive first or last.
        first = cross[[4, 2, 1]] - cross[0]
        last = cross[7] - cross[[3, 5, 6]]
        summary = dict(
            first=first[:, fold >= 3].mean(1),
            last=last[:, fold >= 3].mean(1),
            nonadditive=(cross[7] - cross[0] - first.sum(0))[fold >= 3].mean(0),
        )
    report(
        "correct" + str(k) + "b" + str(layer),
        record,
        "WAVE-02",
        "clamp minus free loss",
        [1, 3, 4, 5, 6],
        W=k,
        block=layer,
        signs=(geo[:, [0, 4, 5]] < 0).sum(0),
        ill=(~masks).sum(),
        pair=summary_delta(
            held(rescue), held((effects[0, 0, :, 0] - effects[0, -2, :, 0]).abs())
        ),
        peers=quant(gaps.flatten()),
        prediction=stack(scores),
        reversal=summary_delta(held(effects[1, 5, :, 0] - effects[1, 0, :, 0])),
        nonflip=((peer_geo[:, :, 4] > 0) & (peer_geo[:, :, -1] > 0)).sum(1),
        comparison=quant(peer_rescue[:, fold >= 3].mean(1)),
        matchedNonflip=summary_delta(excess),
        substitutions=summary,
        transverse=summary_delta(
            held(rescue - (effects[3, 5, :, 0] - effects[3, 0, :, 0]))
        ),
        reciprocal=effects[-1, [0, 5, 15], missing, 0],
        null=stack(null).mean((0, 2)),
        restoration=(effects[:, 0, :, 0] - effects[:, -2, :, 0]).abs().amax(),
    )
    return w, x
