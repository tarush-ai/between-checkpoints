"""Load public sources by revision from a local model directory."""
def download(row, file, cap):
    import os
    from pathlib import Path
    assert row in LOCKED and mode == "seed" + row["seed"]
    assert file in ("model.safetensors", "config.json", "tokenizer.json")
    path = Path(os.environ["BC_DOLMA_CACHE"]) / row["revision"] / file
    assert path.stat().st_size <= cap
    return path.read_bytes()


def public_model(row):
    # Verify files by the original git blob IDs and LFS SHA, independent of the live branch.
    for name, field in [("config.json", "config"), ("tokenizer.json", "tokenizer")]:
        raw0 = download(row, name, 5000000)
        assert (
            hashlib.sha1(f"blob {len(raw0)}\0".encode() + raw0).hexdigest()
            == row[field]
        )
        if field == "tokenizer":
            assert json.loads(raw0)["model"]["vocab"] == lexmodel["vocab"]
        else:
            cfg = json.loads(raw0)
            assert cfg.get("num_hidden_layers", cfg.get("n_layers")) == 16
            assert cfg.get("hidden_size", cfg.get("d_model")) == 384
    buf = download(row, "model.safetensors", int(row["bytes"]))
    assert len(buf) == int(row["bytes"]) and sha(buf) == row["weight_sha256"]
    n = int.from_bytes(buf[:8], "little")
    fields = json.loads(buf[8 : 8 + n])
    gpu = t.frombuffer(bytearray(buf[8 + n :]), dtype=t.uint8).cuda()
    w = {}
    for name, spec in fields.items():
        if name == "__metadata__":
            continue
        lo, hi = spec["data_offsets"]
        assert spec["dtype"] == "F32" and name.startswith("model.transformer.")
        w[name.removeprefix("model.transformer.")] = (
            gpu[lo:hi].view(t.float32).view(spec["shape"])
        )
    assert len(w) == 99 and sum(a.numel() for a in w.values()) == 76394880
    return w


def explicit_heads(w, b, x, override=None):
    # Independent materialization of the causal attention matrix for parity and route edits.
    def W(n):
        return w[f"blocks.{b}.{n}.weight"]

    q, k, v = [
        a.reshape(len(x), -1, 12, 32).transpose(1, 2)
        for a in nn.linear(rms(x) * W("attn_norm"), W("att_proj")).chunk(3, -1)
    ]
    f = t.outer(ar(x.size(1)).float(), 1 / (10000 ** (ar(16).float() / 16))).repeat(
        1, 2
    )

    def rotate(a):
        return f.cos() * a + f.sin() * t.cat([-a[..., 16:], a[..., :16]], -1)

    logit = (rotate(q) @ rotate(k).mT) / math.sqrt(32)
    mask = ar(x.size(1))[:, None] < ar(x.size(1))
    attn = logit.masked_fill(mask, -t.inf).softmax(-1)
    if override:
        attn, v = override(attn, v)
    z = attn @ v
    delta = nn.linear(z.transpose(1, 2).reshape_as(x), W("attn_out"))
    return x + delta, z, attn, v


def parity(w):
    x = w["wte.weight"][short["ids"][:4]]
    y = x
    for b in range(16):
        h, *_ = explicit_heads(w, b, x)
        x = mlp(w, b, h)[0]
        y = block(w, b, y)
    delta = (project(w, x[:, -1].double()) - project(w, y[:, -1].double())).abs().max()
    assert delta < 0.001
    return delta


def roles(w):
    # Single-visit nomination by article contrast on fit frames. Same address mask across runs.
    x, pos, _ = pairs_bank(32)
    # Preserve subjects. Add a verb and a supplied article to make a complete noun phrase cue.
    x = nn.pad(x.repeat_interleave(2, 0), (0, 2))
    pos = pos.repeat_interleave(2) + 2
    i = ar(len(x))
    x[i, pos - 1] = vocab[" saw"]
    x[i, pos] = T([vocab[" an"], vocab[" a"]], I)[i % 2]
    opts = T([[vocab[" old"], vocab[" new"]]], I).expand(len(x), -1).clone()
    opts[1::2] = opts[1::2].flip(1)
    fit = i < len(x) // 2
    result = []
    chosen = []
    for b, historical in [(4, 64), (12, 720)]:
        y, s, _ = prefix(w, x, b)
        j = members[b]
        d = w[keys(b)[1]].T[j].double()
        z = s[i, pos][:, j].double()
        pick = norm(d) * (z[fit][0::2] - z[fit][1::2]).mean(0).abs()
        group = pick.topk(32).indices
        chosen.append(j[group])
        for g in [group, t.where(j == historical)[0]]:
            assert len(g)
            v = z[:, g] @ d[g]
            coh = div(
                norm(v).square(),
                len(g) * (z[:, g].square() * norm(d[g]).square()).sum(1),
            )
            ends = endpoint(w, b, y, pos, stack([0 * v, -v]))
            p = project(w, ends)
            m = margin(p, opts.expand(2, -1, -1))
            gain = ce(p[1], opts[:, 0]) - ce(p[0], opts[:, 0])
            competent = (m[0].view(-1, 2, 2).mean(2) > 0).all(1) & (~fit[::4])
            r = gain.view(-1, 4).mean(1)[competent]
            result.append(
                join2(
                    competent.sum(),
                    r.abs().median() if len(r) else T(float("nan")),
                    coh[~fit].mean(),
                )
            )
    return stack(result), stack(chosen)


def sequence_order(K, r):
    # Two supported successive detections. A sparse bracket bounds observations only.
    out = []
    for role in r.transpose(0, 1):
        ok = role[:, 0] >= 8
        brackets = []
        for v in [role[:, 2] >= 0.5, role[:, 1] >= 0.001]:
            hit = v & ok
            where = t.where(hit[:-1] & hit[1:])[0]
            if not len(where):
                brackets.append(None)
                continue
            ix = int(where[0])
            prior = t.where(ok[:ix] & ~v[:ix])[0]
            brackets.append([K[int(prior[-1])] if len(prior) else None, K[ix]])
        a, b = brackets
        reason = "incompetent" if ok.sum() < 2 else "absent or isolated"
        if a and b:
            reason = "tie" if a[1] == b[1] else "overlap"
            if a[0] is None or b[0] is None:
                reason = "left censored"
            elif a[1] <= b[0]:
                reason = "concentration first"
            elif b[1] <= a[0]:
                reason = "reliance first"
        out.append(dict(n=ok.sum(), brackets=brackets, verdict=reason))
    return out


def seeds(seed):
    k0 = []
    hist = []
    visits = []
    flags = []
    gaps = []
    counts = []
    rows0 = sorted(
        (v for v in LOCKED if v["seed"] == str(seed)), key=lambda v: int(v["step"])
    )
    assert [int(v["step"]) for v in rows0] == PUBLIC
    for row in rows0:
        k = int(row["step"])
        stepcheck()
        try:
            w = public_model(row)
        except OSError:
            publish(
                "alert" + str(k),
                dict(k=T(k)),
                dict(wave="transfer", reason="public transport exhausted", W=k),
            )
            break
        err = parity(w)
        fixed = k in FIXED
        tab, summary = profile(w, k, 16 if small_run else 32, deep=fixed)
        hist.append(tab["census"])
        k0.append(k)
        if fixed:
            s2, pick = roles(w)
            prior = loadpart("reference")["frozen"].long()
            if prior.numel():
                x, pos, o = pairs_bank(16 if small_run else 32)
                y, p, _ = prefix(w, x, 1)
                j = prior[1]
                assert allowed[1, j].all()
                v = p[ar(len(pos)), pos][:, j].double() @ w[keys(1)[1]].T[j].double()
                frozen = response(w, 1, y, pos, o, v)
                tab.update(frozen=frozen["matrix"])
                summary.update(frozen=summary_delta(frozen["actual"][0, frozen["ok"]]))
            summary.update(articles=s2)
            tab.update(article=s2, selected=pick.int())
            flags.append(cat([tab["roles"][1:2], s2]))
            visits.append(k)
            # Require common support at the family level across all models.
            lists = []
            family = []
            for b in range(4):
                actual = tab[f"b{b}g0scores"][0, :, :, 0]
                delta = abs(tab[f"b{b}g0prediction"] - actual)
                keep = tab[f"b{b}g0ok"].bool()
                family.append(keep.sum() // 2)
                lists.append(delta[:, :, keep].mean((1, 2)))
            gaps.append(stack(lists))
            counts.append(stack(family))
        report(
            "seed" + str(seed) + "w" + str(k),
            tab,
            "transfer",
            "eligible mask, nomination and held families",
            [1, 3, 4, 5],
            seed=seed,
            revision=row["revision"],
            prediction=FORECAST_HASH,
            parity=err,
            fixed=fixed,
            **summary,
        )
    data = dict(
        visits=T(k0, I),
        main=T(visits, I),
        series=stack(hist) if hist else T([]),
        flags=stack(flags) if flags else T([]),
        errors=stack(gaps) if gaps else T([]),
    )
    mean = stack(gaps).nanmean((0, 1)) if gaps else None
    transfer = (
        stack(hist)[:, :, hist[0].shape[1] // 2 :, 0].nanmean(2) if hist else None
    )
    maxima = []
    for k in FIXED[-2:]:
        if k in k0:
            v = transfer[k0.index(k)]
            maxima.append(
                dict(W=k, peak=t.where(v == v.max())[0], supported=t.isfinite(v).all())
            )
    report(
        "run" + str(seed),
        data,
        "transfer",
        "separate history, comparable roles",
        [1, 3, 4, 5],
        seed=seed,
        visits=k0,
        fixed=visits,
        available=len(k0) == 25,
        orders=sequence_order(visits, data["flags"]) if flags else [],
        mae=mean,
        support=counts,
        peakDepth=maxima,
        relativeWin=(mean[3] <= 0.95 * mean[:2]) if gaps else None,
        coherence=stack(hist)[:, :, hist[0].shape[1] // 2 :, 0].nanmean(2)
        if hist
        else None,
    )
