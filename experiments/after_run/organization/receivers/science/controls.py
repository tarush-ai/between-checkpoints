"""Discriminators conditional on the original role; never optimize on confirmation sites."""


def residual_controls(w, k):
    token = hosts[reps, :5]
    pos = ar(len(token)) * 0
    ix = ar(len(token))
    train = fold < 3
    x = w["wte.weight"][token]
    table = {}
    summary = []
    for b in range(16):
        x, s, h, *_ = block(w, b, x, record=True)
        if b == 3:
            incoming = x
            upstream = (x - h)[:, 0].double()
        if b not in [5, 14, 15]:
            continue
        u = {5: 1319, 14: int(members[14][0]), 15: 1367}[b]
        assert allowed[b, u]
        vec = s[:, 0, u, None].double() * w[keys(b)[1]][:, u]
        mean = vec[train].mean(0)
        base = x[:, 0].double()
        offset = base * trio
        line = unit(offset[train].mean(0))
        projection = scale(line, offset @ line)
        other = offset - projection
        residual = base - offset
        radial = scale(unit(base), norm(vec))
        # Prespecified fold-preserving donor permutation, broken sign, complement and norm controls.
        donor = ix.clone()
        for mask in [train, ~train]:
            sel = ix[mask]
            sort = sel[norm(offset[mask]).argsort()]
            donor[sort] = sort.roll(1)
        ortho = unit(vec.roll(17, 1) - scale(line, vec.roll(17, 1) @ line))
        edits = stack(
            [
                vec * 0,
                -vec,
                mean - vec,
                vec[donor] - vec,
                -offset,
                offset[train].mean(0) - offset,
                offset[donor] - offset,
                -other,
                -projection,
                -residual,
                -vec + projection,
                -vec + scale(ortho, norm(vec)),
                radial,
                scale(unit(base + vec), norm(base)) - base,
                -vec + vec * trio,
                -vec + vec * ~trio,
                -other + other[donor],
                -other - other[donor],
            ]
        )
        outcomes = []
        for shift in edits:
            y = x.clone()
            y[:, 0] += shift.float()
            final = tail(w, b, y)
            z = project(w, final[:, :4].double())
            outcomes.append(ce(z, token[:, 1:5]))
        damage0 = stack(outcomes) - outcomes[0]
        if b == 15:
            assert damage0[:, :, 1:].abs().max() < 0.0001
        table[f"position{b}"] = damage0.float()
        summary.append(
            dict(
                block=b,
                held=damage0[:, ~train].mean(1),
                reversal=(damage0[1, ~train, 0] < -0.001).sum(),
            )
        )
        if b == 5:
            pair = T([1319, 1338], I)
            peer = members[5][~t.isin(members[5], pair)]
            d = w[keys(b)[1]].T.double()
            active = s[:, 0].double()
            strength = active[train].abs().mean(0) * norm(d)
            gap = (strength[pair, None] - strength[peer]).abs()
            alt = peer[gap.argmin(1)]
            groups = [pair, pair[:1], pair[1:], alt]
            donorStep = (upstream[donor] - upstream) * trio
            transverse = unit(donorStep.roll(17, 1))
            diff = []
            for input0 in [
                0.1 * unit(donorStep),
                -0.1 * unit(donorStep),
                0.1 * transverse,
            ]:
                y = incoming.clone()
                y[:, 0] += input0.float()
                y = block(w, 4, y)
                y, new, *_ = block(w, 5, y, record=True)
                change = new[:, 0].double() - active
                shift = stack([vec * 0] + [-change[:, j] @ d[j] for j in groups])
                out = endpoint(w, 5, y, pos, shift)
                score = ce(project(w, out), token[:, 1].expand(len(shift), -1))
                diff.append(score[1:] - score[:1])
            table["perturbed"] = stack(diff)
            summary[-1].update(
                rescue=stack(diff)[:, :, ~train].mean(2), peer=alt, peerGap=gap.amin(1)
            )
    report(
        "boundary" + str(k),
        table,
        "recipient",
        "position-zero replacements and upstream response",
        [1, 3, 4, 5],
        W=k,
        n=(~train).sum(),
        results=summary,
    )


def projected_overlap(w, b, signals):
    # Exact read matrices. These are preactivation projections, not evidence of causal use.
    first = [signals]
    for n, mult in [("att_proj", 3), ("ff_proj", 2)]:
        weight = w[f"blocks.{b + 1}.{n}.weight"].double()
        gain = w[
            f"blocks.{b + 1}." + ("attn_norm" if mult == 3 else "ff_norm") + ".weight"
        ]
        first.extend((signals * gain @ weight.T).chunk(mult, -1))
    return stack([unit(item) @ unit(item).mT for item in first])


def form_controls(w, k):
    # same form / distinct meaning, synonym / same meaning. Alternating held frames.
    inventory = [
        ("bank", "shore", "loan", "river"),
        ("bat", "club", "cave", "baseball"),
        ("spring", "season", "coil", "winter"),
        ("bark", "voice", "tree", "dog"),
        ("seal", "stamp", "ocean", "letter"),
        ("match", "game", "fire", "sport"),
        ("trunk", "case", "elephant", "luggage"),
        ("pitch", "field", "sound", "soccer"),
    ]
    prompts = []
    for i, (a, other, first, second) in enumerate(inventory):
        for cue in [first, second]:
            for word in [a, other]:
                phrase = (
                    f"The story about the {cue} mentioned the {word}"
                    if i < 4
                    else f"After seeing the {cue} I noticed the {word}"
                )
                prompts.append(phrase)
    x, l = enc(prompts)
    contrasts = []
    for b, h, p, y in layers(w, x):
        z = p[ar(len(x)), l - 1][:, members[b]].double().view(-1, 4, len(members[b]))
        contrasts.append(
            join2(
                dot(unit(z[:, 0]), unit(z[:, 2])),
                dot(unit(z[:, 2]), unit(z[:, 3])),
                dot(unit(z[:, 0]), unit(z[:, 3])),
            )
        )
    data = stack(contrasts)
    report(
        "form" + str(k),
        dict(contrasts=data),
        "capacity",
        "lexical ambiguity nuisance, no sense labels inferred",
        [2, 3, 5],
        W=k,
        held=data[:, 4:].mean(1),
    )


def binding_probe(w, k):
    x = short["ids"][128:160]
    labels = short["options"][64:96].long()
    target = short["gold"][:32].long()
    opts = labels.gather(1, join2(target, 1 - target))
    y = w["wte.weight"][x]
    out = []
    for b in range(16):
        y, p, h, _, _, u, g = block(w, b, y, record=True)
        j = members[b]
        a = u[:, -1, j].double()
        gate = nn.silu(g[:, -1, j].double())
        s = p[:, -1, j].double()

        def association(z):
            return corr(z, (2 * target.double() - 1)[:, None], 0).nan_to_num()

        score = association(
            s[:]
        )  # full descriptive association retained separately from nomination

        def nominate(z):
            return corr(z[:16], (2 * target[:16].double() - 1)[:, None], 0).nan_to_num()

        pick = (
            nominate(s).abs() - t.maximum(nominate(a).abs(), nominate(gate).abs())
        ).argmax()
        # Flip key bit while holding assignment/order constant, exchange one factor at a time.
        v = a[:, pick]
        r = gate[:, pick]
        ix = ar(32) ^ 2
        assert (target[ix] != target).all()
        deltas = (
            stack([r * v, r * v[ix], r[ix] * v, r[ix] * v[ix], (r * 2) * (v / 2)])
            - r * v
        )
        shifted = endpoint(
            w, b, y, ar(32) * 0 + 31, deltas[..., None] * w[keys(b)[1]][:, j[pick]]
        )
        m = margin(project(w, shifted), opts.expand(5, -1, -1))
        assert abs(m[0] - m[4]).max() < 1e-5
        out.append(stack([j[pick].double(), score[pick], *(m[:, 16:].mean(1))]))
    report(
        "binding" + str(k),
        dict(summary=stack(out)),
        "factorization",
        "Key flip, up, gate, both and exact-product sham",
        [1, 3, 4, 5],
        W=k,
        values=stack(out),
    )


def transplants(w, k):
    # Identical article vector on pairs of matched continuations, separately at each hook.
    text = [
        f"{prefix} {a}"
        for prefix in [
            "I found",
            "She saw",
            "They had",
            "They wanted",
            "I noticed",
            "He liked",
            "We saw",
            "We found",
            "I carried",
            "She brought",
            "We tried",
            "He needed",
            "We heard",
            "I got",
            "She wanted",
            "He gave",
        ]
        for a in ("an", "a")
    ]
    x, l = enc(text)
    selected = []
    for b, j in [(4, 64), (12, 720)]:
        y, p, *_ = prefix(w, x, b)
        for i in (0, 1):
            ix = ar(len(x) // 2) * 2 + i
            pos = l[ix] - 1
            v = p[ix, pos, j, None].double() * w[keys(b)[1]][:, j]
            o = T([[vocab[" old"], vocab[" new"]]], I).expand(len(ix), 2)
            if i:
                o = o.flip(1)
            q = response(w, b, y[ix], pos, o, v)
            selected.append(q["matrix"])
    report(
        "letters" + str(k),
        dict(transfer=stack(selected)),
        "recipient",
        "same article different prefix, B4 and B12",
        [1, 3, 4, 5],
        W=k,
        matrices=stack(selected),
    )
