"""A2, one sequential read. Keep matched controls compact and all token data private."""

special = T([8999, 24407, 11072, 13019, 1591, 1944, 1926, 12052, 12411, 2114, 5035, 22342], I)
# Final control is B14U838. B1 addresses are retained only if eligible.
special = special[mask[special]]
index = t.searchsorted(ids, special)
rank_dates = [
    0,
    1000,
    2000,
    2400,
    2800,
    2880,
    3100,
    4040,
    5000,
    7460,
    9600,
    14400,
    20000,
    24840,
    28800,
    29052,
]


def extract(k, buf):
    memo = {}

    def decode_one(k, b):
        get, p, info = checked(k, b)
        memo["p"] = p
        memo["get"] = get
        return get, p, info

    def native_one(k, get, b):
        ans = native_row(k, get, b)
        memo["row"] = ans
        return ans

    state, row = ds.bio_day(k, buf, ok, ids, decode_one, native_one)
    p = memo["p"]
    get = memo["get"]
    # Use the original signed lexical, copying and binding halves plus the common scale.
    ts = tasks(p)[:5]
    paired0 = t.stack([t.stack([v[::2].mean(0), v[1::2].mean(0)]) for v in ts])
    bind = (p[2] * gs[:, None]).view(2, 16, M).mean(1)
    h = t.cat([paired0, bind[None]]).float()
    scale = (layered(h[:, 0]).square().sum(-1) / eligible.sum(-1)).sqrt()
    signal = h / scale[:, blocks][:, None].clamp_min(1e-12)
    active = (signal[:, 0] * signal[:, 1] > 0) & (signal.abs().amin(1) > 1.5)
    state.update(
        scale=scale,
        dual=(active.sum(0) >= 2).sum().int(),
        screened=(active[:, focal].sum(0) >= 2),
        signed=signal[:, :, index],
    )
    if row is None:
        return state, None, None
    seq, source, live, pos, ce, f, e, arg, clip = memo["row"]
    loc = arg & 131071
    peak = get("legacy")[:147456].view(2, 16, 3, 1536)[:, :, 1].reshape(2, U)[:, ids]
    power = get("A2").reshape(2, U)[:, ids]
    start = loc % 2048 == 0
    early = t.arange(48, device=dev)[None, None, :] < (row["loc"] // 2048)[:, :, None]
    offers = seq[:, 0].view(2, 48)
    available = live.view(2, 48)
    repeated = offers[:, None, :] == row["token"][:, :, None]
    earlier = early & repeated & row["start"][:, :, None]
    # Biggest crowd in each half. Record ties in the count separately from unknown BF16 ties.
    count = t.zeros((2, 98304), device=dev, dtype=t.int32)
    count.scatter_add_(1, loc, t.ones_like(loc, dtype=t.int32))
    largest, where = count.max(1)
    hit = loc == where[:, None]
    mass = e.sum(0).expand(2, -1)

    def share(take, value):
        return div((take * value).sum(1), value.sum(1))

    b1 = blocks == 1
    crowd = t.stack(
        [
            largest,
            (count == largest[:, None]).sum(1),
            where % 2048,
            (hit & b1).sum(1),
            share(hit, power),
            share(hit, mass),
            share(start, power),
            share(start, mass),
            div((hit[:, b1] * power[:, b1]).sum(1), power[:, b1].sum(1)),
            div((hit[:, b1] * mass[:, b1]).sum(1), mass[:, b1].sum(1)),
            (hit & (arg >> 17 == 1)).sum(1),
            (hit[:, b1]).sum(1) / b1.sum(),
        ],
        1,
    )
    # Score the highest weighted site using pre-update norms, separately in each half.
    weighted = peak * get("theta").reshape(3, U)[2, ids]
    scores = t.zeros((2, 98304), device=dev)
    scores.scatter_add_(1, loc, weighted)

    def winner():
        site = scores.argmax(1)
        vec = weighted * (loc == site[:, None])
        return t.stack(
            [ids[vec.argmax(1)], site, div(vec.max(1).values, vec.sum(1))], 1
        )

    first = winner()
    scores.scatter_add_(1, loc[:, focal[1:]], -weighted[:, focal[1:]])
    weighted[:, focal[1]] = 0
    second = winner()
    o = seq[:, 1:] == 50279
    r = loc[:, index] // 2048 + T([[0], [48]], I)
    j = loc[:, index] % 2048
    row.update(
        earlier=earlier.sum(2).int(),
        earlierLive=(earlier & available[:, None]).sum(2).int(),
        offers=offers.int(),
        availability=available,
        crowd=crowd.float(),
        contest=t.stack([first, second]).float(),
        specialSite=loc[:, index].int(),
        specialEOS=(j > 0) & (seq[r, (j - 1).clamp_min(0)] == 50279),
        specialSign=1 - 2 * (arg[:, index] >> 17).float(),
        specialPower=power[:, index],
        specialE=e[:, index].sum(0),
        lr=S["learning_rate"][k],
        loss=S["loss"][k],
        specialMove=get("movement").reshape(3, U)[:, special],
        specialGrad=get("grad").reshape(3, U)[:, special],
        sampleAbs=f[live][:, focal].abs().double().sum(0),
        ends=o.sum().int(),
    )
    assert (row["peak"] >= 0).all() and (row["power"] >= 0).all()
    peer = t.stack(
        [
            start.float().mean(0),
            power.mean(0),
            peak.mean(0),
            mass[0],
            ((arg >> 17).float().mean(0)),
        ]
    )
    return state, row, peer


def run_observations():
    global ledger
    token_lock()
    ledger = t.cat(
        [arr("occ" + str(i), I).view(-1, 96, 9) for i in range((N - 2) // 128 + 1)]
    )
    assert len(ledger) == N - 1
    lex = vocabulary()
    publish(
        "lexicon",
        dict(
            space=(lex["spaces"] > 0),
            line=(lex["nl"] > 0),
            letters=lex["letters"],
            title=lex["title"],
            special=special,
        ),
        dict(control=special),
    )
    volume = 0
    for lo, hi in req["segments"]:
        records = []
        daily = []
        # Nominate matched peers on the following 64 calendar clocks (supported batches only) per ranked date.
        sums = t.zeros((5, M), device=dev, dtype=F)
        dates = []
        for k, buf in stream([u for u in range(lo, hi) if u in visible]):
            state, row, peer = extract(k, buf)
            records.append(state)
            if row is not None:
                daily.append(row)
                sums += peer
                dates.append(k)
                volume += 1
                for q in rank_dates:
                    if q < k <= q + 64:
                        if q not in buckets:
                            buckets[q] = [t.zeros_like(sums), []]
                        buckets[q][0] += peer
                        buckets[q][1].append(k)
        if not records:
            continue
        z = stackmap(records)
        summary = dict(
            w=z["w"][[0, -1]],
            states=len(records),
            n=len(daily),
            dual=z["dual"].float().mean(),
        )
        if daily:
            a = stackmap(daily)
            z.update(a)
            z["specialPeers"] = (sums[:, index] / len(dates)).float()
            both = a["start"].all(-1)
            strict = both & a["eligible"].all(-1)
            summary.update(
                starts=a["start"].sum((0, 1)),
                both=both.sum(),
                same=(both & a["sameSite"]).sum(),
                active=strict.sum(),
                activeSame=(strict & a["sameSite"]).sum(),
                earlier=a["earlier"].sum((0, 1)),
                earlierActive=(a["earlierLive"] * a["eligible"]).sum((0, 1)),
                crowd=a["crowd"].mean((0, 1)),
                winner=(a["contest"][:, 0, :, 0] == 24407).sum(),
                secondary=(a["contest"][:, 1, :, 0] == 8999).sum(),
                signed=a["polarity"].float().mean((0, 1)),
                powers=a["power"].mean((0, 1)),
                peak=a["peak"].mean((0, 1)),
            )
        publish("bio" + str(lo), z, summary)
    for q, (s, b) in buckets.items():
        publish(
            "peers" + str(q),
            dict(u=T(b, I), stats=(s / len(b)).float()),
            dict(day=q, n=len(b)),
        )
    assert volume == 25164
    publish(
        "volume", dict(updates=T(volume, I)), dict(updates=volume, peers=list(buckets))
    )


buckets = {}
