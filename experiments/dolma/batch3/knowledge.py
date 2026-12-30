from facts import *

items = [
    (a, b)
    for key, p in [("us", [v[:2] for v in chains]), ("world", geo)]
    for (a, b), q in zip(p, np.array(load("recall29052")[key]).T)
    if q[:2].all() and one(b) and b not in a
]
n = len(items)
ix = torch.arange(n)
targets = torch.tensor([token(b) for a, b in items])


def setup(m, f):
    return Last(m, [enc(f.format(a)) for a, b in items])


def scores(m, L):
    vals = []
    for scale in torch.arange(1, 9) / 8:
        with torch.enable_grad():
            x, p = L.run(ix, lambda i, v: v * scale, grad=True)
            l = m.logits(x).log_softmax(1)[ix, targets]
            vals.append(torch.stack(torch.autograd.grad(l.sum(), p), 1) / scale)
    return torch.stack(vals).mean(0) * L.act


m = Decoder(29052)
a, b = [scores(m, setup(m, f)).flatten(1) for f in formats[:2]]
score = torch.minimum(a, b)
# Prefer fact-specific contributions over generic location predictors
score -= score.mean(0)
sel = score.topk(10).indices
ref = setup(m, formats[0]).act.abs().mean(0)
ctrl = []
for row in sel.tolist():
    c = []
    for u in row:
        i, j = divmod(u, 1536)
        v = next(
            i * 1536 + k
            for k in (ref[i] - ref[i, j]).abs().argsort().tolist()
            if i * 1536 + k not in row + c
        )
        c.append(v)
    ctrl.append(c)
write("knowledge_lock", dict(items=items, units=sel.tolist(), control=ctrl))
for step in [29052, 29042]:
    m = Decoder(step)
    data = []
    for f in formats[2:]:
        L = setup(m, f)
        L.check()
        clean = m.logits(L.out)

        def effect(u):
            mask = torch.ones(n, 24576)
            mask.scatter_(1, u, 0)
            y = m.logits(L.run(ix, lambda i, v: v * mask.view(n, 16, -1)[:, i])[0])
            return (clean.log_softmax(1) - y.log_softmax(1))[ix, targets]

        eff = effect(sel)
        null = effect(torch.tensor(ctrl))
        unrelated = torch.stack(
            [effect(sel.roll(j, 0)) for j in (1, 5, 9, 13, 17)]
        ).mean(0)
        data.append(
            torch.stack(
                [
                    (clean.argmax(1) == targets).float(),
                    eff,
                    null,
                    unrelated,
                    eff - null,
                    eff - unrelated,
                ],
                1,
            )
        )
    d = torch.stack(data)
    print(step, n, stats(d.mean(0)), flush=True)
    write(
        "knowledge" + str(step),
        dict(ci=stats(d.mean(0)), by_prompt=[stats(v) for v in d], raw=d.tolist()),
    )
