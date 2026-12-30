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


s = json.load(open("subset_choices.json"))
us = s["candidates"]
null = s["rand"]
alt = json.load(open("alternative.json"))["pair"]
words = json.load(open("../nouns.json"))
random.Random(132).shuffle(words)
items = [(words[j], words[j + 1]) for j in range(0, 256, 2)]


def new(para):
    return [
        enc(
            f"{a} : A\n{b} : B\n"
            + (["Selected item: ", "The requested object is "][para])
            + w
            + ".\n"
            + w
            + " :"
        )
        for w, v in items
        for a, b in [(w, v), (v, w)]
    ]


for step in [29052, 29042]:
    m = Decoder(step)
    load(train)
    ref = last.act.flatten(1)
    r = {}
    for para in [0, 1]:
        last = Last(m, new(para))
        last.check()
        sign = torch.tensor([1.0, -1.0]).repeat(len(items))
        base = margin(last.out, torch.arange(last.n))
        valid = (base.view(-1, 2) > 0).all(1)
        if step == 29052:
            np.save(f"valid{para}.npy", valid)
        valid = torch.tensor(np.load(f"valid{para}.npy"))
        z = dict(
            eligible=int(valid.sum()),
            competence=ci((base.view(-1, 2) > 0).all(1)),
            support=support(s["units"], s["ctl"], ref),
        )
        for kind, idx in [("single", alt), ("halves", [1365, 2730])]:
            rates = []
            for q in [us, null]:
                y = torch.stack(
                    [
                        intervene([u for j, u in enumerate(q) if bit >> j & 1])
                        for bit in idx
                    ]
                )
                hit = ((y < -1e-4).all(0) & (base > 0)).view(-1, 2)[valid]
                rates.append(hit.any(1).float())
                z[kind + ("ranked" if q == us else "null")] = dict(
                    orders=hit.sum(0).tolist(),
                    count=int(hit.any(1).sum()),
                    rate=ci(rates[-1]),
                    indices=torch.where(valid)[0][hit.any(1)].tolist(),
                )
            z[kind + "_excess"] = ci(rates[0] - rates[1])
        r[para] = z
        print(
            step,
            para,
            z["eligible"],
            z["singleranked"]["orders"],
            z["halvesranked"]["orders"],
            z["halves_excess"],
            z["support"]["order"],
            flush=True,
        )
    write("transfer" + str(step), r)
