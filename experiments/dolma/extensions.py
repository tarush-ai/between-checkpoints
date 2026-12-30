from tasks import *


def article(ids):
    token = one(" an")
    rows = []
    for i, line in enumerate(ids.cpu().tolist()):
        if token in line[15:]:
            j = line.index(token, 15)
            rows.append((i, j))
    ix = tensor(rows)
    x = ids[ix[:, 0, None], ix[:, 1, None] + torch.arange(-15, 1, device=device)]
    return ix, x


def attributed(m, x):
    y = m.w["wte.weight"][x].detach().requires_grad_()
    products = []

    def observe(i, old, new, p, *a):
        if i < 14:
            products.append(p)

    logits = m.logits(m(x, observer=observe, hidden=y)[:, -1])
    loss = logits.log_softmax(1).max(1).values.sum()
    grad = torch.autograd.grad(loss, products)
    scores = torch.stack(
        [(p.detach()[:, -1] * g[:, -1]) for p, g in zip(products, grad)], 1
    )
    return scores.topk(5, dim=-1).indices


def discover_group(m, x, background):
    other = x.clone()
    other[:, -1] = one(" a")

    def freq(ids):
        idx = attributed(m, ids)
        return F.one_hot(idx, 1536).float().sum(2).mean(0)

    hubs = freq(background) > 0.2
    delta = (freq(x) - freq(other)).masked_fill(hubs, -2)
    layers = delta.max(1).values.topk(6).indices
    units = delta[layers].argmax(1)
    return layers, units, hubs


def community(m, ids, selection):
    ix, x = article(ids[288:])
    if selection is None:
        _, d = article(ids[32:288])
        selection = discover_group(m, d, ids[32:288, :16])
    layers, units, hubs = selection
    chosen = dict(zip(layers.tolist(), units.tolist()))
    eligible = (attributed(m, x)[:, layers] == units[None, :, None]).any((1, 2))
    with torch.no_grad():
        clean = m.logits(m(x)[:, -1]).log_softmax(1)
        vocab = json.loads((cache / "vocab.json").read_text())
        vowels = tensor(
            [
                i
                for i, s in enumerate(vocab)
                if s.startswith(" ") and s[1:2].lower() in list("aeiou")
            ]
        )

        def run(group, retain=False):
            def patch(i, old, new, p, A, q, k, h, v):
                if i not in chosen:
                    return
                mask = (
                    hubs[i].clone()
                    if retain
                    else torch.zeros(1536, device=device, dtype=torch.bool)
                )
                if i in group:
                    mask[group[i]] = True
                if not retain:
                    mask = ~mask
                new[:, -1] = h[:, -1] + F.linear(p[:, -1] * mask, m.layer(i, "ff_out"))

            lp = m.logits(m(x, patch)[:, -1]).log_softmax(-1)
            return torch.stack(
                [(clean.exp() * (clean - lp)).sum(-1), lp[:, vowels].logsumexp(1).exp()]
            )

        rng = np.random.default_rng(1713)
        randoms = [
            {
                i: int(rng.choice([j for j in range(1536) if j != u]))
                for i, u in chosen.items()
            }
            for _ in range(5)
        ]
        other = x.clone()
        other[:, -1] = one(" a")
        r = dict(
            ix=ix,
            layers=layers,
            units=units,
            hubs=hubs,
            eligible=eligible,
            nec=run(chosen),
            suff=run(chosen, True),
            layer=run({}, True),
            single=torch.stack([run({i: u}) for i, u in chosen.items()]),
            random=torch.stack([run(g) for g in randoms]),
            clean=clean[:, vowels].logsumexp(1).exp(),
            control=m.logits(m(other)[:, -1]).softmax(1)[:, vowels].sum(1),
        )
        return selection, r


@torch.no_grad()
def lines(m):
    rng = np.random.default_rng(1713)
    vocab = json.loads((cache / "vocab.json").read_text())
    words = [
        [
            i
            for i, w in enumerate(vocab)
            if w.startswith(" ")
            and len(w) == n
            and w[1:].isascii()
            and w[1:].islower()
            and w[1:].isalpha()
        ]
        for n in [4, 6]
    ]
    nl = one("\n")
    seq = []
    for _ in range(192):
        pre = [
            sum([list(rng.choice(pool, 8)) + [nl] for j in range(6)], [])
            for pool in words
        ]
        post = [list(rng.choice(pool, 8)) for pool in words]
        seq.extend([a + b for a in pre for b in post])
    x = tensor(seq)
    assert len(set(map(tuple, seq))) == len(seq)
    scores = []
    for b in x.split(64):
        states = []

        def tap(i, old, y, *a):
            if i == 3:
                states.append(y)

        h = m(b, tap)

        def score(y):
            return m.logits(y[:, -1]).log_softmax(1)[:, nl]

        values = [score(h)]
        for offset in [0, 1, 2, 4]:
            z = states[0].clone()
            z[:, -2:] = z[torch.arange(len(z), device=device) ^ offset, -2:]
            values.append(score(m(b, start=4, hidden=z)))
        torch.testing.assert_close(values[0], values[1])
        scores.append(torch.stack(values, 1))
    return {"newline": torch.cat(scores).reshape(192, 4, 5), "tokens": x}


def main():
    ids = panel()
    selection = None
    for step in [29052, 29042]:
        torch.manual_seed(1713)
        m = load(step)
        qualify(m)
        selection, r = community(m, ids, selection)
        save(f"community{step}", r)
        print("community", step, stamp(), flush=True)
        save(f"lines{step}", lines(m))
        print("lines", step, stamp(), flush=True)


if __name__ == "__main__":
    main()
