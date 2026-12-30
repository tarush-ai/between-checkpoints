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
    tr = torch.cat(
        [
            sample(words[j * 32 : j * 32 + 32], s)
            for j, s in enumerate(
                [
                    "The {} past the gate",
                    "The {} alongside the road",
                    "The {} above the door",
                ]
            )
        ]
    )
    means = torch.stack([p.mean(0) for p in forward(tr, record=True)[1]])
    if step == 29052:
        fit = tr.reshape(3, 64, -1)[:, :16].flatten(0, 1)
        clean = measure(fit)
        empty = measure(fit, mask(0, -1))
        trials = []
        import itertools

        for k in [48, 128]:
            for omit in [(j,) for j in range(8)] + list(
                itertools.combinations(range(8), 2)
            ):
                b = mask(k, -1)
                b.view(-1)[order[list(omit)]] = False
                f = ratio(measure(fit, b))[0]
                if abs(f - 1) > 0.16:
                    continue
                c = ratio(measure(fit, ~b))[0]
                trials.append((abs(f - 1) + abs(c), k, omit, f, c))
        print(sorted(trials)[:6], flush=True)
        if not trials:
            break
        _, k, omit, *_ = min(trials)
        b = mask(k, -1)
        b.view(-1)[order[list(omit)]] = False
        gen = torch.Generator().manual_seed(156)
        randoms = [
            b.gather(
                1, torch.stack([torch.randperm(1536, generator=gen) for i in range(16)])
            )
            for _ in range(3)
        ]
        write(
            "pp_choices",
            dict(trials=trials, k=k, omit=omit, units=torch.nonzero(b).tolist()),
        )
    test = torch.cat(
        [
            sample(words[96:], s)
            for s in ["The {} opposite the school", "The {} below the window"]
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
    print(step, k, omit, r, flush=True)
    write("pp" + str(step), r)
