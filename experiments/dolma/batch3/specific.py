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
# refine high attributions by requiring weak responses for every other fact
w = torch.minimum(a, b)
z = torch.maximum(a.abs(), b.abs())
high, idx = z.topk(2, dim=0)
other = torch.where(idx[0] == ix[:, None], high[1], high[0])
rank = w - 1.5 * other
sel = rank.topk(3).indices
ref = setup(m, formats[0]).act.abs().mean(0)
ctrl = []
for row in sel.tolist():
    c = []
    for u in row:
        i, j = divmod(u, 1536)
        c.append(
            next(
                i * 1536 + k
                for k in (ref[i] - ref[i, j]).abs().argsort().tolist()
                if i * 1536 + k not in row + c
            )
        )
    ctrl.append(c)
templates = [
    "Our offices are in {},",
    "A flight to {},",
    "The weather in {},",
    "We arrived in {},",
]
write(
    "specific_lock",
    dict(items=items, units=sel.tolist(), ctrl=ctrl, templates=templates),
)
for step in [29052, 29042]:
    m = Decoder(step)
    out = []
    for f in templates:
        L = setup(m, f)
        clean = m.logits(L.out)

        def evalset(u):
            mask = torch.ones(n, 24576)
            mask.scatter_(1, u, 0)
            y = m.logits(L.run(ix, lambda i, v: v * mask.view(n, 16, -1)[:, i])[0])
            return torch.stack(
                [
                    (clean.log_softmax(1) - y.log_softmax(1))[ix, targets],
                    (y.argmax(1) == targets).float(),
                ],
                1,
            )

        e = evalset(sel)
        c = evalset(torch.tensor(ctrl))
        unrelated = torch.stack(
            [evalset(sel.roll(j, 0)) for j in [1, 5, 9, 13, 17, 21, 25, 29]]
        ).mean(0)
        out.append(
            torch.stack(
                [
                    (clean.argmax(1) == targets).float(),
                    e[:, 0],
                    c[:, 0],
                    unrelated[:, 0],
                    e[:, 0] - c[:, 0],
                    e[:, 0] - unrelated[:, 0],
                    e[:, 1],
                    unrelated[:, 1],
                ],
                1,
            )
        )
    z = torch.stack(out)
    print(step, stats(z.mean(0)), flush=True)
    write("specific" + str(step), dict(ci=stats(z.mean(0)), raw=z.tolist()))
