"""One read per weight save, including the two saved Adam vectors on full restarts."""


def matrices(k):
    state = json.loads(raw("state" + str(k)))
    f, part = inputs["snap" + str(k)]
    if k == 0:
        n, h = state["pins"]["model.pt"]
        buf = os.pread(f, n, 0)
        assert state["order"][0] == "model.pt" and sha(buf) == h
        m = t.load(io.BytesIO(buf), map_location=dev, weights_only=True)
        return {"model/" + n: v for n, v in m.items()}
    assert state["sha256"] == part["sha256"] and state["meta"]["update"] == k
    buf = bytearray(part["size"])
    assert os.preadv(f, [buf], 0) == len(buf) and sha(buf) == part["sha256"]
    gpu = t.frombuffer(buf, dtype=t.uint8).cuda()
    off = 0
    values = {}
    for name, dtype, shape, n in state["layout"]:
        if name.startswith(("model/", "m1/", "m2/")):
            assert dtype == "float32" and math.prod(shape) * 4 == n
            values[name] = gpu[off : off + n].view(t.float32).view(shape)
        off += n
    assert (off + 31) // 32 * 32 == len(buf) == state["bytes"] and sum(
        key.startswith("model/") for key in values
    ) == 99
    assert (len(values) == 297) == (state["tier"] == "full")
    return values


def vectors(m, prefix="model"):
    paths = []
    for i, units in enumerate(members):
        key = prefix + "/transformer.blocks." + str(i)
        up, gate = m[key + ".ff_proj.weight"].chunk(2)
        writer = m[key + ".ff_out.weight"].T
        paths.append(t.stack([up, gate, writer])[:, ids[units] % 1536])
    return t.cat(paths, dim=1)


def first_exposure():
    # Every preceding step must be observable. Do not impute occurrences inside reserves.
    global first_cues
    first_cues = t.zeros((50304, 64), device=dev)
    lexicon = nn.one_hot(panel["ids"][:64].long().flatten(), 50304).view(64, -1, 50304).sum(1).float().T
    lexicon = (lexicon > 0).float()
    lexicon /= lexicon.sum(1, keepdim=True).clamp_min(1)
    stop = next((k for k in range(1, N) if k not in visible), N)
    first = t.full((2, 50304), N, device=dev, dtype=I)
    for start in range(1, stop, 16):
        n = min(16, stop - start)
        b = bytearray(os.pread(inputs["tokens"][0], n * 393216, (start - 1) * 393216))
        ids0 = (t.frombuffer(b, dtype=t.int16).cuda().long() & 65535).view(n, 96, 2048)
        active = ledger[start - 1 : start - 1 + n, :, 7] > 0
        tokens = ids0.flatten()
        initial0 = t.full((50304,), len(tokens), device=dev, dtype=I)
        initial0.scatter_reduce_(0, tokens, ar(len(tokens)), reduce="amin")
        idx = t.where((initial0 < len(tokens)) & (first[0] == N))[0]
        off = initial0[idx]
        prior = off[:, None] - ar(32) - 1
        ok0 = (prior // 2048 == off[:, None] // 2048) & ((tokens[prior] == 50279).long().cumsum(1) == 0)
        first_cues[idx] = (lexicon[tokens[prior]] * ok0[:, :, None]).sum(1)
        for j, z in enumerate([ids0, ids0[:, :, 1:]]):
            dates = (ar(n) + start)[:, None, None].expand_as(z)
            take = t.ones_like(z, dtype=t.bool) if j == 0 else active[:, :, None].expand_as(z)
            first[j].scatter_reduce_(0, z[take], dates[take], reduce="amin")
    return stop, first


def preference(probs):
    # Held L hosts at q31, C intact vs broken, B assignment-balanced domain 1.
    l = probs[248:312].view(4, 8, 2, -1)[:, 1::2]
    c = probs[192:224].view(2, 16, -1)[:, 1::2]
    b = probs[144:160]
    return t.cat(
        [
            (l[:, :, 0] - l[:, :, 1]).mean(1),
            (c[0] - c[1]).mean(0, keepdim=True),
            (b * gs[16:, None]).mean(0, keepdim=True),
        ]
    )


def matrix_view(k, m, p, get, prev):
    paths = vectors(m)
    v = paths[2]
    h = representation(p)
    z = layered(h).permute(2, 1, 0, 3).double()
    writers = nn.pad(v, (0, 0, 0, 1))[pad].double()
    y = z @ writers[:, None]
    sham = z @ nn.pad(v[wrong], (0, 0, 0, 1))[pad][:, None].double()

    def gram(x):
        return norm(x) @ norm(x).mT

    # Common random signed permutation on the input side preserves every singular value.
    gram_maps = []
    for i in range(15):
        later = "model/transformer.blocks." + str(i + 1) + "."

        def maps(key):
            att = m[key + "att_proj.weight"] * m[key + "attn_norm.weight"]
            ff = m[key + "ff_proj.weight"] * m[key + "ff_norm.weight"]
            return t.stack([gram(y[i] @ a.double().T) for a in (*att.chunk(3), *ff.chunk(2))])

        matrices0 = maps(later)
        sham0 = y[i][:, :, rotation] * flip
        variants = []
        for key, rows in [("att", 3), ("ff", 2)]:
            gain = m[later + ("attn_norm" if key == "att" else "ff_norm") + ".weight"]
            for a in (m[later + key + "_proj.weight"] * gain).chunk(rows):
                variants.append(gram(sham0 @ a.double().T))
        gram_maps.append(t.stack([matrices0, t.stack(variants)]))
    hv = get("H").double()
    # Compute logits only on the 280 real H rows. Never score O.
    real = t.cat([ar(160), ar(120) + 192])
    vocab = m["model/transformer.ff_out.weight"].double()
    lp = (hv[real] @ vocab.T).log_softmax(1)
    check = (lp[ar(64), successor] - get("natural").double()).abs()
    assert check.max() < 1.0e-4
    p0 = t.zeros((312, len(vocab)), device=dev, dtype=F)
    p0[real] = lp.exp()
    pr = preference(p0)
    # Reliability of the native and written axes on disjoint hosts.
    common = dict(
        save=T(k, I),
        native=gram(z).float(),
        coactivity=gram(z.abs()).float(),
        write=gram(y).float(),
        sham=gram(sham).float(),
        preferred=gram(pr).float(),
        maps=t.stack(gram_maps).float(),
        scale=y.norm(dim=-1).float(),
        transfer=(norm(y[:, 0]) @ norm(y[:, 1]).mT).float(),
        check=check.max(),
        logp=get("natural").clone(),
        marg=get("scores")[:96, 3].clone(),
        readout=(p0[:64].sqrt() @ vocab_projection).float(),
        internal=(p[0].float() @ projection).float(),
    )
    if k < exposure_stop:
        unobserved = (first_seen[0] > k) & (ar(50304) < 50280)
        before = (first_seen[0] > k) & (first_seen[0] <= k + 100) & (first_seen[0] < exposure_stop)
        target = first_seen[1] <= k
        se = lp[:64].std(0)
        # Is the *raw* pre-exposure output direction related to which N hosts
        # share preceding context with the first later input? Use each token once.
        ix = t.where(before & (first_seen[0] <= k + 20) & (first_cues.std(1) > 0))[0]
        x0 = first_cues[ix].double()
        y0 = vocab[ix] @ hv[:64].T
        y1 = vocab[50280 + ar(len(ix)) % 24] @ hv[:64].T

        def similarity(a, b):
            return corr(a, b, 1).nansum()

        common["precontext"] = t.stack(
            [
                T(len(ix)),
                similarity(x0, y0),
                similarity(x0, y0.roll(1, 0)),
                similarity(x0, y1),
                similarity(x0, lp[:64, ix].T),
            ]
        )
        common["unseen"] = t.stack(
            [
                t.stack(
                    [
                        ix.sum(),
                        se[ix].mean(),
                        vocab[ix].norm(dim=1).mean(),
                        m["model/transformer.wte.weight"][ix].double().norm(dim=1).mean(),
                    ]
                )
                for ix in (
                    unobserved,
                    unobserved & target,
                    unobserved & ~target,
                    before,
                    ar(50304) >= 50280,
                )
            ]
        )
    common["exact_pairs"] = save_neighbors(k, p0[:64], p[0])
    current = dict(k=k, w=v, h=h, y=y, prob=p0[:64].clone(), n=p[0].float())
    if prev is not None and all(i in visible for i in range(prev["k"], k + 1)) and k - prev["k"] <= 20:
        s = prev["h"] * h
        reliable = (
            (h.abs().amin(1) > 0.75)
            & (prev["h"].abs().amin(1) > 0.75)
            & (h.prod(1) > 0)
            & (prev["h"].prod(1) > 0)
        )
        reverse = reliable & (s.amax(1) < 0)
        angle = cos(v, prev["w"])
        valid = (v.norm(dim=1) > 1e-8) & (prev["w"].norm(dim=1) > 1e-8)
        common["flips"] = t.stack(
            [
                t.stack(
                    [
                        q.sum(1),
                        (q * (-angle)).sum(1),
                        (q & (-angle > 0.8)).sum(1),
                        (q * (-angle[wrong])).sum(1),
                    ]
                )
                for q in (reverse & valid, reliable & ~reverse & valid)
            ]
        )
        # Attribute clean probability losses among competitors on the same host.
        diff = p0[:64] - prev["prob"]
        gain = diff[ar(64), successor]
        lost = (-diff).clamp_min(0)
        lost[ar(64), successor] = 0
        neighbors = (norm(vocab[successor]) @ norm(vocab).T).topk(33).indices
        near_mass = lost.gather(1, neighbors).sum(1)
        leader = prev["n"].abs().argmax(1)
        delta = p[0].float() - prev["n"]
        common["competitors"] = t.stack(
            [
                gain,
                lost.sum(1),
                near_mass,
                lost.amax(1),
                lost.argmax(1),
                ids[leader],
                delta[ar(64), leader],
                delta[ar(64), wrong[leader]],
            ],
            1,
        )
        if len(m) == 297:
            # Unseen-address decoding. Targets are signed prior responses, not present levels.
            first, second = vectors(m, "m1"), vectors(m, "m2")
            if k and k - 1 in visible:
                for name, x in [("moment1", first), ("moment2", second)]:
                    assert t.allclose(
                        get(name).reshape(3, U)[:, ids],
                        x.double().norm(dim=-1).float(),
                        rtol=2e-6,
                        atol=1e-30,
                    )
            # Exact on archived restarts. Validate the angular bound against a direct
            # effective-rate dispersion on the same coordinates, with no model pass.
            if k - 1 in visible:
                ideal = first.double() / (second.double().div(1 - 0.95**k).sqrt() + 1e-8)
                common["direct_cv"] = (
                    div(
                        first.double().norm(dim=-1) * ideal.norm(dim=-1), (first.double() * ideal).sum(-1)
                    )
                    .square()
                    .sub(1)
                    .clamp_min(0)
                    .sqrt()[:, sentinels]
                )

                common["anisotropy"] = restart_directions(k, first, second, ideal)
                common["channels"] = common_coordinates(m, first, second, ideal)

            def sketch(q):
                return (norm(q) @ moment_projection).transpose(0, 1).flatten(1)

            base = t.cat(
                [h.flatten(0, 1).T, paths.norm(dim=-1).T, nn.one_hot(blocks, 16).float(), sketch(paths)],
                1,
            )
            length = t.cat([first.norm(dim=-1), second.norm(dim=-1)]).T
            common["memory"] = (
                t.cat([base, length, sketch(first), sketch(second), prev["h"][:, 1].T], 1)[::16]
                .float()
                .contiguous()
            )
    return common, current


def live_geometry(m, p, k, get, buf, prior):
    seq, src, active, pos, ce, f, e, arg, clip = native_row(k + 1, get, buf)
    v = vectors(m)[2]
    n = p[0].float()
    live = seq[ar(96), pos]
    eligible0 = active[None] & (live[None] != panel["ids"][:64, -1, None])
    z = t.stack([norm(n[:, q] @ v[q]) @ norm(f[:, q] @ v[q]).T for q in members])
    sim = norm(n) @ norm(f).T
    hit = seq[ar(96)[:, None], (pos[:, None] + ar(3) - 3).clamp_min(0)]
    text = (hit[None] == panel["ids"][:64, None, -4:-1]).sum(2)
    idx = t.stack([z[:3].mean(0), sim, text.float()]).masked_fill(~eligible0, -t.inf).argmax(2)
    assert eligible0[ar(64), idx].all()
    out = (z[:, ar(64), idx]).permute(1, 2, 0)
    # Frozen initial gate/up projection scores with a re-pairing control.
    now = initial[0] @ norm(embedding[live]).T
    earlier = initial[1] @ norm(embedding[seq[ar(96), (pos - 1).clamp_min(0)]]).T
    xy = t.stack([now, earlier, now * earlier, now * earlier[wrong], f.T])
    use = active & (pos > 0)
    gram0 = xy[:, :, use].reshape(5, -1).double()
    controls = t.stack([gram0 @ gram0.T, gram0.sum(1)[:, None].expand(-1, 5)])
    output = dict(
        match=out.float(),
        matcher=idx.short(),
        conjunction=controls,
        input_summary=t.bincount((seq[active].flatten() % 64), minlength=64).float(),
        input_loss=ce[active].mean(),
        input_n=use.sum() * M,
    )
    if k > 0 and k - 1 in visible:
        output.update(energy(k, m, prior, get, clip[0]))
    return output


def restart_directions(k, first, second, ideal):
    # Was disagreement with momentum concentrated on the incoming side because
    # all units share a small number of unusually variable residual coordinates?
    a = first.double()
    v = second.double()

    def cv(movement):
        return (
            div(a.norm(dim=-1) * movement.norm(dim=-1), (a * movement).sum(-1))
            .square()
            .sub(1)
            .clamp_min(0)
            .sqrt()
        )

    actual = cv(ideal)
    common = cv(a / ((v[:, :, rotation] / (1 - 0.95**k)).sqrt() + 1e-8))
    neighbor = cv(a / ((v[:, wrong] / (1 - 0.95**k)).sqrt() + 1e-8))
    squared = div(v, v.sum(-1, keepdim=True))
    mode = squared.argmax(-1)
    own = squared.amax(-1)
    effective = div(t.ones_like(actual), squared.square().sum(-1))
    output = []
    for index in members:
        profile = squared[:, index].mean(1)
        counts = nn.one_hot(mode[:, index], 384).double().mean(1)
        output.append(
            t.stack(
                [
                    actual[:, index].nanmedian(1).values,
                    common[:, index].nanmedian(1).values,
                    neighbor[:, index].nanmedian(1).values,
                    own[:, index].nanmedian(1).values,
                    effective[:, index].nanmedian(1).values,
                    counts.amax(1),
                    counts.argmax(1),
                    profile.amax(1),
                    profile.argmax(1),
                    (actual[:, index] > 1.0).double().mean(1),
                ],
                1,
            )
        )
    return t.stack(output, 1)


def common_coordinates(m, first, second, ideal):
    # Choose with even positions in the eligible layer ordering, evaluate with odd.
    # Remove both vectors' components in the selected subspace. Also ask whether
    # the norm gain alone nominates the same channels for up/gate and writer.
    results = []
    for layer, index in enumerate(members):
        learn = index[::2]
        test = index[1::2]
        v = second[:, learn].double()
        average = div(v, v.sum(-1, keepdim=True)).nanmean(1)
        ordered = average.argsort(-1, descending=True)
        x = first[:, test].double()
        y = ideal[:, test]
        scale = m["model/transformer.blocks." + str(layer) + ".ff_norm.weight"].double().abs()
        by_gain = scale.argsort(descending=True)

        def cv(keep):
            a = x * keep[:, None]
            b = y * keep[:, None]
            return (
                div(a.norm(dim=-1) * b.norm(dim=-1), (a * b).sum(-1)).square().sub(1).clamp_min(0).sqrt()
            )

        keep = t.ones((3, 384), device=dev, dtype=t.bool)
        reference = cv(keep)
        rows = []
        for size in (1, 4, 16):
            big = keep.scatter(1, ordered[:, :size], False)
            random = keep.scatter(1, rotation[:size].expand(3, -1), False)
            gain = keep.scatter(1, by_gain[:size].expand(3, -1), False)
            main = cv(big)
            selected = ~big
            rows.append(
                t.stack(
                    [
                        reference.nanmedian(1).values,
                        main.nanmedian(1).values,
                        cv(random).nanmedian(1).values,
                        cv(gain).nanmedian(1).values,
                        div(main, reference).nanmedian(1).values,
                        div((x.square() * selected[:, None]).sum(-1), x.square().sum(-1))
                        .nanmedian(1)
                        .values,
                        div((y.square() * selected[:, None]).sum(-1), y.square().sum(-1))
                        .nanmedian(1)
                        .values,
                        (selected & ~gain).sum(1) / size,
                        scale[ordered[:, 0]],
                        scale.median().expand(3),
                    ],
                    1,
                )
            )
        results.append(t.stack(rows, 1))
    return t.stack(results, 1)


def save_neighbors(k, prob, n):
    # Within fixed 960-clock eras. Exact Hellinger across the entire N vocabulary.
    # One row per candidate, storing distances only and discarding no disk evidence.
    if rolling_readout and (
        k // 960 != rolling_readout[-1][0] // 960
        or k - rolling_readout[-1][0] > 20
        or not all(j in visible for j in range(rolling_readout[-1][0], k + 1))
    ):
        rolling_readout.clear()
    x = prob.sqrt()
    y = norm(n.double())
    result = t.full((48, 5), t.nan, device=dev, dtype=F)
    for j, (prior, u, v) in enumerate(rolling_readout):
        if k - prior < 40:
            continue
        h = ((x - u).square().sum(1) * 0.5).sqrt()
        r = 1 - (y * v).sum(1)
        result[j] = t.stack([T(prior), T(k), h.mean(), h.max(), r.mean()])
    rolling_readout.append((k, x, y))
    return result


def energy(k, m, before, after, clip):
    # Unit weighted sign counts can be dominated by tiny gradients. Measure the
    # additive cross term in the moment's squared norm against injected energy.
    get = lambda data, key: data(key).reshape(3, U)[:, ids].double()
    a = get(before, "moment1")
    b = get(after, "moment1")
    q = get(after, "grad") * clip
    delivered = get(after, "alignment")
    old, new = angles(a, b, q)
    x, y = 0.9 * a, 0.1 * q
    cross = b.square() - x.square() - y.square()
    opp = old[0] < 0
    reversal = (new[0] < 0) & (delivered > 0)

    def aggregate(values):
        return t.stack([layered(z.double()).sum(-1) for z in values], -1)

    # Columns are additive across arbitrary slices and times.
    data = aggregate(
        [
            x.square(),
            y.square(),
            cross,
            cross.clamp_min(0),
            cross.clamp_max(0),
            y.square() * opp,
            y.square() * reversal,
            reversal,
            old[0].isfinite(),
            new[0].isfinite(),
            delivered.nan_to_num(),
            delivered.isfinite(),
            y.square() * (delivered < 0),
            y.square() * (new[0] < 0),
        ]
    )
    result = dict(energy=data)
    if len(m) == 297:
        moment = vectors(m, "m1").double()
        sq = vectors(m, "m2").double()
        mass = div(sq, sq.sum(2, keepdim=True))
        dimension = div(t.ones_like(x), mass.square().sum(-1))
        # Dependence on the *prior* denominator. Its relation to the next
        # disagreement cannot arise from reusing the incoming gradient in v.
        weighted = moment / ((sq / (1 - 0.95**k)).sqrt() + 1e-8)
        cv = (
            div(moment.norm(dim=2) * weighted.norm(dim=2), (moment * weighted).sum(2))
            .square()
            .sub(1)
            .clamp_min(0)
            .sqrt()
        )
        target = reversal.double()
        at_risk = (new[0] < 0) & delivered.isfinite()
        panels = []
        for z in [cv, dimension]:
            cuts = layered(z).masked_fill(pad[None] == M, t.nan)
            score = cuts.argsort(2).argsort(2)
            index = t.empty_like(blocks)
            index[t.cat(members)] = t.cat([ar(len(i)) for i in members])
            ranks = score[:, blocks, index] / eligible.sum(1)[blocks]
            panels.append(
                t.stack(
                    [
                        aggregate(
                            [
                                select & at_risk,
                                select * target,
                                select,
                                select * y.square(),
                                select * target * y.square(),
                            ]
                        )
                        for select in (ranks < 0.25, ranks >= 0.75)
                    ]
                )
            )
        result["risk"] = t.stack(panels)
    return result
