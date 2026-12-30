from choices import *
from replay import Last
from scipy.stats import binomtest

rows = panelq()
g = np.array(json.load(open("choices29052.json"))["5"])
valid = [j for j in range(0, len(rows) - 1, 2) if min(g[j]) > 0]
train = [j for j in valid if j < 72]
test = [j for j in valid if j >= 72]
print(len(train), len(test), flush=True)


def load(ix, para=0):
    global last, sign
    last = Last(m, batch([rows[j] for j in ix], 5, para))
    last.check()
    sign = torch.tensor([1.0, -1.0]).repeat(len(ix))


def margin(z, ix):
    return (z * rms(z) * direction(m)).sum(1) * sign[ix]


def estimate():
    with torch.enable_grad():
        ix = torch.arange(last.n)
        out, p = last.run(ix, lambda i, p: p, grad=True)
        grad = torch.autograd.grad(margin(out, ix).sum(), p)
    return torch.stack([v.detach() * u for v, u in zip(p, grad)], 1).flatten(1)


def intervene(units, ix=None, bits=None, donor=None):
    if ix is None:
        ix = torch.arange(last.n)
    loc = {}
    for j, u in enumerate(units):
        loc.setdefault(u // 1536, []).append((j, u % 1536))

    def edit(i, p):
        if i in loc:
            js, us = zip(*loc[i])
            q = p[:, us]
            y = 0.0 if donor is None else donor[:, js]
            p[:, us] = y if bits is None else torch.where(bits[:, js], y, q)
        return p

    return margin(last.run(ix, edit, min(loc))[0], ix)


rng = np.random.default_rng(678)


def randoms(units):
    return [int(u // 1536 * 1536 + rng.integers(1536)) for u in units]


def metrics(x):
    return ci(x.view(-1, 2).mean(1))


def support(units, ctl, ref):
    ix = torch.arange(last.n)
    base = margin(last.out, ix)
    a = last.act.flatten(1)[:, units]
    ref = ref[:, units]
    data = dict(
        clean=metrics(base),
        zero=metrics(base - intervene(units)),
        order=ci((base - intervene(units)).view(-1, 2)),
        random=metrics(base - intervene(ctl)),
    )
    for key, t in [
        ("mean", ref.mean(0).expand_as(a)),
        ("same", None),
        ("opposite", None),
    ]:
        if t is None:
            dist = torch.cdist(a.abs(), ref.abs())
            parity = ix[:, None] % 2 == torch.arange(len(ref))[None, :] % 2
            path = D / f"donor_{len(ix)}_{para}_{key}.json"
            if step == 29052:
                write(
                    path.stem,
                    dist.masked_fill(parity != (key == "same"), torch.inf)
                    .argmin(1)
                    .tolist(),
                )
            j = torch.tensor(json.loads(path.read_text()))
            t = ref[j]
            data[key + "_mismatch"] = metrics(
                (a.abs() - t.abs()).norm(dim=1) / a.norm(dim=1)
            )
        data[key] = metrics(base - intervene(units, donor=t))
    return data


def exhaustive(units):
    bits = (torch.arange(4096)[:, None] >> torch.arange(12) & 1).bool()
    y = torch.cat(
        [
            intervene(units, torch.arange(2).repeat(len(b)), b.repeat_interleave(2, 0))
            for b in bits.split(128)
        ]
    ).view(-1, 2)
    result = []
    for z in y.T:
        minimal = []
        for i in np.where(z.numpy() < -1e-4)[0].tolist():
            if not any(i & j == j for j in minimal):
                minimal.append(i)
        pairs = [(i, j) for i in minimal for j in minimal if i < j and not i & j]
        pair = min(pairs, key=lambda p: max(z[p[0]], z[p[1]]).item()) if pairs else None
        result.append(
            dict(
                flips=int((z < -1e-4).sum()),
                minimal=minimal,
                disjoint=len(pairs),
                best=pair,
            )
        )
    return result, y


for step in [29052, 29042]:
    m = Decoder(step)
    load(train)
    ref = last.act.flatten(1)
    if step == 29052:
        e = estimate()
        a = e.view(-1, 2, 24576).mean(0).min(0).values
        stable = (ref.mean(0).abs() / ref.std(0).clamp_min(1e-5)) > 3
        units = a.masked_fill(~stable, -torch.inf).topk(12).indices.tolist()
        ctl = randoms(units)
        anchor = min(train, key=lambda j: min(g[j]))
        load([anchor])
        e = estimate()
        flips = e[int(g[anchor].argmin())].clone()
        flips[: 12 * 1536] = -torch.inf
        candidates = flips.topk(12).indices.tolist()
        rand = randoms(candidates)
        print("choices", units, anchor, g[anchor], candidates, flush=True)
        write(
            "subset_choices",
            dict(
                train=train,
                test=test,
                units=units,
                ctl=ctl,
                anchor=anchor,
                candidates=candidates,
                rand=rand,
            ),
        )
    load([anchor])
    r = {}
    for label, us in [("ranked", candidates), ("random", rand)]:
        r[label], table = exhaustive(us)
        np.save(f"{label}{step}.npy", table.numpy())
        print(step, label, [(z["flips"], z["disjoint"]) for z in r[label]], flush=True)
    if step == 29052:
        pairs = [z["best"] for z in r["ranked"] if z["best"]]
        selected = pairs[0] if pairs else [1365, 2730]
        write("alternative", dict(pair=selected, qualified=bool(pairs)))
    for para in [0, 1]:
        load(test, para)
        s = support(units, ctl, ref)
        for key, us in [("flips", candidates), ("null", rand)]:
            base = margin(last.out, torch.arange(last.n))
            subs = [[u for j, u in enumerate(us) if b >> j & 1] for b in selected]
            y = torch.stack([intervene(c) for c in subs])
            s[key] = dict(
                both=int(((y < -1e-4).all(0) & (base > 0)).view(-1, 2).any(1).sum()),
                effects=[metrics(base - z) for z in y],
                full=metrics(base - intervene(us)),
                margins=y.tolist(),
            )
        r[str(para)] = s
        print(step, para, s["zero"], s["mean"], s["flips"]["both"], flush=True)
    write("subset" + str(step), r)
