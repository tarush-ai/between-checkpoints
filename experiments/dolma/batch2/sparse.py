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


sizes = [8, 32, 128, 512, 1024, 2048, 4096, 8192, 16384, 24576]
for step in [29052, 29042]:
    m = Decoder(step)
    direction = m.w["ln_f.weight"] * (
        m.w["ff_out.weight"][enc(" is")[0]] - m.w["ff_out.weight"][enc(" are")[0]]
    )
    tr = sample(words[:96], "The {} outside the building")
    test = sample(words[96:224], "The {} around the corner")
    with torch.enable_grad():
        y, p = forward(tr, record=True)
        print("competence", ci(y.detach()), flush=True)
        grad = torch.autograd.grad(y.sum(), p)
    means = torch.stack([v.detach().mean(0) for v in p])
    if step == 29052:
        score = torch.stack(
            [
                ((v.detach() - v.detach()[torch.arange(len(v)) ^ 1]) * g).mean(0).sum(0)
                for v, g in zip(p, grad)
            ]
        )
        order = score.abs().flatten().argsort(descending=True)
        write("sparse_order", [divmod(int(j), 1536) for j in order])
        gen = torch.Generator().manual_seed(806)
        perms = [
            torch.stack([torch.randperm(1536, generator=gen) for _ in range(16)])
            for _ in range(3)
        ]
    del p, grad
    clean = measure(test)
    empty = measure(test, torch.zeros(16, 1536, dtype=torch.bool))
    print(step, ci(clean), ci(empty), flush=True)
    res = {"intact": ci(clean), "empty": ci(empty), "gap": ci((clean - empty).mean(1))}
    for k in sizes:
        mask = torch.zeros(24576, dtype=torch.bool)
        mask[order[:k]] = True
        mask = mask.view(16, 1536)
        vals = []
        for a in [mask] + [mask.gather(1, r) for r in perms]:
            vals.append(torch.stack([measure(test, a), measure(test, ~a)]))
        f, c = vals[0]
        rf, rc = torch.stack(vals[1:]).mean(0)
        res[k] = dict(
            f=ratio(f),
            c=ratio(c),
            random_f=ratio(rf),
            random_c=ratio(rc),
            adv_f=ratio(f - rf + empty),
            adv_c=ratio(rc - c + empty),
        )
        print(step, k, res[k]["f"], res[k]["c"], flush=True)
        write("sparse" + str(step), res)
