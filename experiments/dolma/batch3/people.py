from common import *

N = np.array(names()[:184]).reshape(-1, 2)
formats = [
    "At lunch, {} and {} sat together. {} handed a note to",
    "After {} and {} arrived, {} passed the ball to",
    "Both {} and {} were there. {} sent a letter to",
    "At the party, {} and {} met. {} gave a gift to",
    "The two friends, {} and {}, were talking. {} said hello to",
    "While {} and {} were chatting, {} whispered to",
    "One afternoon {} and {} were alone. {} turned to",
    "In the kitchen, {} and {} were cooking. {} handed the spoon to",
    "Last night {} and {} met for dinner. {} spoke to",
    "During practice {} and {} were playing. {} threw the ball to",
]


def io(m, pairs, fmt, ed=None, screen=False):
    P = []
    targets = []
    for pair in pairs:
        for a, b in [pair, pair[::-1]]:
            for s, o in [(a, b), (b, a)]:
                P.append(fmt.format(a, b, s))
                targets.append([token(o), token(s)])
    x, t = ids(P)
    r = torch.arange(len(t))
    hs = []

    def hook(i, old, y, p, A, q, k, h, v):
        z = v[r, t].view(-1, 12, 32)
        if screen:
            h.requires_grad_()
            h.retain_grad()
            hs.append((h, z))
            y.copy_(mlp(m, i, h))
        if ed:
            a = [j for l, j in ed if i == l]
            if a:
                zz = z.clone()
                zz[:, a] = z[r ^ 1][:, a]
                h[r, t] += F.linear((zz - z).flatten(1), m.layer(i, "attn_out"))
                y[r, t] = mlp(m, i, h[r, t])

    with torch.set_grad_enabled(screen):
        l = m.logits(m(x, hook)[r, t]).gather(1, torch.tensor(targets))
        gap = (l[:, 0] - l[:, 1]).view(-1, 2, 2).mean(1)
        if screen:
            gap.sum().backward()
            return torch.stack(
                [
                    (
                        (h.grad[r, t] @ m.layer(i, "attn_out")).view(-1, 12, 32)
                        * (z - z[r ^ 1])
                    ).sum((0, 2))
                    for i, (h, z) in enumerate(hs)
                ]
            )
    return gap


def slots(m, pairs, fmt):
    out = []
    for a in np.array_split(pairs, math.ceil(len(pairs) / 12)):
        P = [
            fmt.format(x, v, y, w)
            for x, y in a
            for v in ["short", "tall"]
            for w in ["short", "tall"]
        ]
        x, t = ids(P)
        b = []

        def hook(i, o, y, *_):
            b.append(y[torch.arange(len(t)), t])

        m(x, hook)
        out.append(torch.stack(b, 1).reshape(-1, 2, 2, 16, 384))
    return torch.cat(out)


def axes(x):
    c = x.mean((0, 1, 2))
    return c, torch.stack(
        [F.normalize(x.diff(dim=j).mean((0, 1, 2)), dim=-1) for j in (1, 2)]
    )


def assess(x, read, edit):
    c, w = read
    y = torch.tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]]).view(1, 2, 2, 2, 1)

    def score(b, w=w):
        return ((b - c).unsqueeze(3) * w).sum(-1) * y > 0

    def joint(a):
        return a.all(3).float().mean((1, 2))

    good = score(x)
    one = score(x, w.mean(0))
    out = [
        *good.float().mean((1, 2)).unbind(1),
        joint(good),
        joint(one),
        joint(good) - joint(one),
    ]
    for j in range(2):
        d = edit[1][j]
        delta = ((x.flip(j + 1) - x) * d).sum(-1, keepdim=True)
        flip = good & ~score(x + delta * d)
        rand = good & ~score(x + delta * d.roll(99, -1))
        a, b = flip.float().mean((1, 2)).unbind(1)
        target = [a, b][j]
        other = [b, a][j]
        out.extend(
            [target, other, target - other, target - rand.float().mean((1, 2))[:, j]]
        )
    return torch.stack(out, 2)


if __name__ == "__main__":
    m = Decoder(29052)
    gaps = torch.stack([io(m, N[:24], f) for f in formats])
    print(gaps.mean(1), flush=True)
    write("io_search", gaps.tolist())
    x = slots(m, N[:36], "At school, {} is {}. At school, {} is {}.")
    read = axes(x[:12])
    edit = axes(x[12:24])
    v = assess(x[24:], read, edit).mean(0)
    i = int(v[:, [0, 1, 4, 7, 8, 11, 12]].min(1).values.argmax())
    write("slot_lock", [i, v.tolist()])
    for step in [29052, 29042]:
        m = Decoder(step)
        if step == 29042:
            x = slots(m, N[:36], "At school, {} is {}. At school, {} is {}.")
        res = []
        for fmt in [
            "Today, {} looks {}. Today, {} looks {}.",
            "Everyone says {} is {}. Everyone says {} is {}.",
        ]:
            a = assess(slots(m, N[36:], fmt), axes(x[:12]), axes(x[12:24]))[:, i]
            print(step, i, a.mean(0), flush=True)
            res.append(dict(ci=stats(a), raw=a.tolist()))
        write("slots" + str(step), res)
