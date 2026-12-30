from people import *

i, j = load("routing_lock")[1][0]


def edges(m, fmt, site=None):
    P = []
    targets = []
    for pair in N[24:]:
        for a, b in [pair, pair[::-1]]:
            for s, o in [(a, b), (b, a)]:
                P.append(fmt.format(a, b, s))
                targets.append([token(o), token(s)])
    x, t = ids(P)
    r = torch.arange(len(t))
    assert t.min() == t.max()
    matches = x == torch.tensor(targets)[:, 0, None]
    subj = x == torch.tensor(targets)[:, 1, None]
    assert (matches.sum(1) == 1).all() and (subj.sum(1) == 2).all()
    loc = torch.stack(
        [
            matches.long().argmax(1),
            subj.long().argmax(1),
            t - subj.flip(1).long().argmax(1),
            t - 1,
        ],
        1,
    )
    mass = []

    def hook(l, old, y, p, A, q, k, h, v):
        if l != i:
            return
        a = A[:, j, -1]
        mass.append(a.gather(1, loc))
        if site is None:
            return
        val = F.linear(
            old * rms(old) * m.layer(i, "attn_norm"),
            m.layer(i, "att_proj")[768 + j * 32 : 768 + (j + 1) * 32],
        )
        # substitute other first-mentioned name's value at just one source; freeze attention
        b = loc[:, site]
        donor = loc[:, 1 if site == 0 else 0]
        d = (val[r, donor] - val[r, b]) * a[r, b, None]
        new = h[:, -1] + F.linear(d, m.layer(i, "attn_out")[:, 32 * j : 32 * j + 32])
        y[:, -1] = mlp(m, i, new)

    L = m.logits(m(x, hook)[:, -1]).gather(1, torch.tensor(targets))
    return (L[:, 0] - L[:, 1]).view(-1, 2, 2).mean(1), mass[0].view(-1, 2, 2, 4).mean(1)


for step in [29052, 29042]:
    m = Decoder(step)
    out = []
    for row in load("routing" + str(step))[1:]:
        f = row["fmt"]
        g, h = edges(m, f)
        costs = [g - edges(m, f, k)[0] for k in range(4)]
        out.append(dict(mass=stats(h), cost=[stats(c) for c in costs]))
    print(step, out, flush=True)
    write("edges" + str(step), out)
