from base import *

words = json.loads((HERE / "nouns.json").read_text())


def sample(words, pat):
    ids = [enc(pat.format(w + s)) for w in words for s in ["", "s"]]
    return torch.tensor(ids)


def forward(ids, mask=None, record=False):
    prods = []

    def obs(i, old, x, p, A, q, k, h, v):
        if record:
            prods.append(p)
        if mask is not None:
            x.copy_(
                h + F.linear(torch.where(mask[i], p, means[i]), m.layer(i, "ff_out"))
            )

    x = m(ids, obs, hidden=m.w["wte.weight"][ids].requires_grad_(record))
    return (x[:, -1] * rms(x[:, -1]) * direction).sum(1).view(-1, 2) * torch.tensor(
        [1, -1]
    ), prods


def measure(b, mask=None):
    return torch.cat([forward(q, mask)[0] for q in b.split(64)])


def ratio(v):
    a = (v - empty).mean(1)
    b = (clean - empty).mean(1)
    r = a.mean() / b.mean()
    return ci(r + (a - r * b) / b.mean(), 0.05 / len(sizes))


sizes = [1]
order = torch.tensor([1536 * l + u for l, u in json.load(open("sparse_order.json"))])


def mask(k, j):
    b = torch.zeros(24576, dtype=torch.bool)
    b[order[:k]] = True
    if j >= 0:
        b[order[j]] = False
    return b.view(16, 1536)


for step in [29052, 29042]:
    m = Decoder(step)
    direction = m.w["ln_f.weight"] * (
        m.w["ff_out.weight"][enc(" is")[0]] - m.w["ff_out.weight"][enc(" are")[0]]
    )
    tr = sample(words[:96], "The {} outside the building")
    means = torch.stack([p.mean(0) for p in forward(tr, record=True)[1]])
    if step == 29052:
        fit = sample(words[:48], "The {} inside the store")
        clean = measure(fit)
        empty = measure(fit, mask(0, -1))
        trials = []
        for k in [48, 128, 512]:
            for j in range(16):
                b = mask(k, j)
                f = ratio(measure(fit, b))[0]
                if abs(f - 1) > 0.13:
                    continue
                c = ratio(measure(fit, ~b))[0]
                trials.append((abs(f - 1) + abs(c), k, j, f, c))
        print(trials, flush=True)
        if not trials:
            break
        _, k, j, *_ = min(trials)
        b = mask(k, j)
        gen = torch.Generator().manual_seed(153)
        randoms = [
            b.gather(
                1, torch.stack([torch.randperm(1536, generator=gen) for i in range(16)])
            )
            for _ in range(3)
        ]
        write(
            "balance_choices",
            dict(trials=trials, k=k, j=j, units=torch.nonzero(b).tolist()),
        )
    test = torch.cat(
        [
            sample(words[96:], s)
            for s in ["The {} under the bridge", "The {} beyond the fence"]
        ]
    )

    def pair(b):
        return measure(test, b).reshape(2, -1, 2).mean(0)

    clean = pair(None)
    empty = pair(mask(0, -1))
    f, c = pair(b), pair(~b)
    rf = torch.stack([pair(a) for a in randoms]).mean(0)
    rc = torch.stack([pair(~a) for a in randoms]).mean(0)
    r = dict(
        f=ratio(f),
        c=ratio(c),
        random_f=ratio(rf),
        random_c=ratio(rc),
        adv_f=ratio(f - rf + empty),
        adv_c=ratio(rc - c + empty),
        clean=ci(clean),
        gap=ci((clean - empty).mean(1)),
    )
    print(step, k, j, r, flush=True)
    write("balance" + str(step), r)
