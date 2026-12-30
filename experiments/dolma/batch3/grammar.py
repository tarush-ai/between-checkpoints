from common import *

regular = [s for s in load("../nouns") if one(s) and one(s + "s")]
np.random.default_rng(134).shuffle(regular)
irr = [
    s.split("/")
    for s in """man/men woman/women child/children person/people mouse/mice goose/geese foot/feet tooth/teeth ox/oxen louse/lice die/dice fungus/fungi cactus/cacti stimulus/stimuli alumnus/alumni nucleus/nuclei radius/radii focus/foci syllabus/syllabi criterion/criteria phenomenon/phenomena bacterium/bacteria medium/media curriculum/curricula datum/data analysis/analyses basis/bases crisis/crises thesis/theses axis/axes diagnosis/diagnoses hypothesis/hypotheses parenthesis/parentheses oasis/oases appendix/appendices matrix/matrices index/indices vertex/vertices larva/larvae formula/formulae antenna/antennae vertebra/vertebrae genus/genera corpus/corpora thesis/theses""".split()
]
irr = list(dict.fromkeys(map(tuple, irr)))


def panelg(words, fmt):
    return [
        fmt.format(w) + " " + v + " here."
        for pair in words
        for j, w in enumerate(pair)
        for v in (["is", "are"] if not j else ["are", "is"])
    ]


def collect(m, P, edit=None, trace=False):
    results = []
    acts = []
    products = []
    scales = []
    for st in range(0, len(P), 64):
        x, t = ids(P[st : st + 64])
        r = torch.arange(len(x))
        a = []
        b = []
        s = []

        def hook(i, old, y, p, *_):
            if edit and i == edit[0]:
                y[:, :, edit[1]] = 0
            if trace:
                a.append(y[r, t])
                b.append(p[r, t - 3])
                s.append(y.square().mean((0, 1)))

        out = m(x, hook)
        lp = (
            m.logits(out[r[:, None], t[:, None] + torch.arange(-3, 0)])
            .log_softmax(-1)
            .gather(2, x[r[:, None], t[:, None] + torch.arange(-2, 1)].unsqueeze(-1))
            .squeeze(-1)
        )
        results.append(torch.stack([lp.sum(1), lp[:, 0]], 1))
        if trace:
            acts.append(torch.stack(a, 1))
            products.append(torch.stack(b, 1))
            scales.append(torch.stack(s))
    y = torch.cat(results).view(-1, 2, 2, 2)
    gap = y[:, :, 0] - y[:, :, 1]
    if not trace:
        return gap
    return (
        gap,
        torch.cat(acts).reshape(-1, 2, 16, 384),
        torch.cat(products)[::2].view(-1, 2, 24576),
        torch.stack(scales).mean(0),
    )


def nsi(x):
    a, b = x.double().flatten(2).unbind(1)
    n = len(a)
    h = (
        torch.rand(500, n, generator=torch.Generator().manual_seed(412)).argsort(1)
        < n // 2
    )
    H = torch.cat([torch.ones(1, n), h]).double()

    def totals(a, b):
        return H @ (a - b) + b.sum(0)

    u = totals(a, b)
    v = (a + b).sum(0) - u
    q = totals(a * a, b * b)
    p = (a * a + b * b).sum(0) - q
    S = (
        1
        - ((a * b).sum(0) - u * v / n)
        / ((q - u * u / n) * (p - v * v / n)).clamp_min(1e-25).sqrt()
    ) / 2
    return ((S[0] - S[1:].mean(0)) / S[1:].std(0).clamp_min(1e-10)).view(16, -1)


def search(m, P):
    gap, a, b, s = collect(m, P, trace=True)
    z = nsi(a)
    d = b[:, 1] - b[:, 0]
    # select using contextual number, including invariant noun forms
    score = d.mean(0) / d.std(0).clamp_min(1e-8)
    print("top", z.max(), gap.mean((0, 1)), len(regular), score.abs().max())
    # independent gradient screen for causal reliance
    x, t = ids(P[::2])
    r = torch.arange(len(x))
    acts = []
    with torch.enable_grad():

        def hook(i, o, y, *_):
            y.requires_grad_()
            acts.append(y)

        l = m.logits(m(x, hook)[r, t - 3])
        loss = (
            (l[:, token("is")] - l[:, token("are")]).view(-1, 2)
            @ torch.tensor([1.0, -1.0])
        ).mean() / 2
        g = torch.stack(
            [(v * w).sum((0, 1)) for v, w in zip(acts, torch.autograd.grad(loss, acts))]
        )
    rank = z.topk(5).indices
    power = g.masked_fill(z > 1, -torch.inf).topk(5).values.sum(1)
    print(
        [(i, round(float(z[i].max()), 2), round(float(power[i]), 3)) for i in range(16)]
    )
    i = (
        int(power.masked_fill(z.max(1).values < 2, -torch.inf).argmax())
        if z.max() > 2
        else int(z.max(1).values.argmax())
    )
    sel = rank[i].tolist()
    causal = g[i].masked_fill(z[i] > 1, -torch.inf)
    causal[sel] = -torch.inf
    top = causal.topk(5).indices.tolist()
    used = set(top + sel)
    ctrl = []
    for u in top + sel:
        j = next(j for j in (s[i] - s[i, u]).abs().argsort().tolist() if j not in used)
        used.add(j)
        ctrl.append(j)
    return [
        i,
        sel,
        top,
        ctrl[:5],
        ctrl[5:],
        score.abs().argmax().item(),
        z[i, sel + top].tolist(),
    ]


if __name__ == "__main__":
    words = [(w, w + "s") for w in regular]
    m = Decoder(29052)
    lock = search(m, panelg(words[:64], "Yesterday the {}"))
    write("gram_lock", lock)


def measure(m, words, fmt, lock):
    i, sel, top, c, d, u, _ = lock
    P = panelg(words, fmt)
    gap, a, b, s = collect(m, P, trace=True)
    z = nsi(a)[i, sel + top]
    costs = [
        (gap - collect(m, P, (i, k))).mean(1)
        for k in [sel, top, c, d, sel[:1], top[:1], c[:1], d[:1]]
    ]
    y = b[:, 1, u] - b[:, 0, u]
    return dict(
        z=z.tolist(),
        gap=stats(gap),
        cost=[stats(w) for w in costs],
        diff=[
            stats(costs[j] - costs[k])
            for j, k in [(1, 0), (1, 2), (0, 3), (5, 4), (5, 6)]
        ],
        unit=stats(y),
        wins=int((y > 0).sum()),
        n=len(y),
    )


def morph(m, words, fmt, u=None):
    P = [fmt.format(w) for pair in words for w in pair]
    b = []
    for st in range(0, len(P), 64):
        x, t = ids(P[st : st + 64])
        a = []

        def hook(i, old, y, p, *_):
            a.append(p[torch.arange(len(x)), t])

        m(x, hook)
        b.append(torch.cat(a, 1))
    d = torch.cat(b)[1::2] - torch.cat(b)[::2]
    if u is None:
        score = d.mean(0) / d.std(0).clamp_min(1e-8)
        return int(score.abs().argmax()), int(score[score.abs().argmax()].sign())
    y = d[:, u[0]] * u[1]
    h = (
        torch.randint(2, (5000, len(y)), generator=torch.Generator().manual_seed(88))
        * 2.0
        - 1
    )
    return [
        len(y),
        stats(y),
        int((y > 0).sum()),
        float(((h @ y >= y.sum()).sum() + 1) / 5001),
    ]


if __name__ == "__main__":
    u = morph(m, words[:64], "Today the {} near the door")
    write("syntax_lock", u)
    for step in [29052, 29042]:
        m = Decoder(step)
        res = [
            measure(m, words[64:], fmt, lock)
            for fmt in ["Apparently the {}", "Perhaps the {}"]
        ]
        for row in res:
            print(step, row["z"], row["diff"][:2], row["unit"], flush=True)
        tests = [
            words[64:],
            irr,
            [p for p in irr if p[0].endswith("s") and p[1].endswith("s")],
            [p for p in irr if not p[0].endswith("s") and not p[1].endswith("s")],
        ]
        out = [
            [morph(m, w, fmt, k) for w in tests]
            for fmt, k in [
                ("Recently the {}", (lock[5], 1)),
                ("Apparently the {} by the window", u),
            ]
        ]
        print(u, out, flush=True)
        write("grammar" + str(step), dict(grammar=res, morph=out))
