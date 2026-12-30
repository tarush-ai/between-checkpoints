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


import inspect, textwrap

src = (
    textwrap.dedent(inspect.getsource(Decoder.__call__))
    .replace("__call__", "relp")
    .replace("rms(x)", "rms(x).detach()")
    .replace("rms(h)", "rms(h).detach()")
    .replace("(A @ v)", "(A.detach() @ v)")
    .replace(
        "product = F.silu(gate) * up",
        "raw = gate * gate.sigmoid().detach() * up\n        product = (raw + raw.detach()) / 2",
    )
)
exec(src)


def rank(ids):
    ps = []

    def observe(i, old, x, p, *args):
        ps.append(p)

    with torch.enable_grad():
        y = relp(m, ids, observe, hidden=m.w["wte.weight"][ids].requires_grad_())[:, -1]
        margins = (y * rms(y).detach() * direction).sum(1).view(-1, 2) * torch.tensor(
            [1, -1]
        )
        grad = torch.autograd.grad(margins.sum(), ps)
    torch.testing.assert_close(margins.detach(), measure(ids), atol=0.001, rtol=0.001)
    score = torch.stack(
        [
            ((v.detach() - v.detach()[torch.arange(len(v)) ^ 1]) * g).mean(0).sum(0)
            for v, g in zip(ps, grad)
        ]
    )
    return score.abs().flatten().argsort(descending=True), torch.stack(
        [p.detach().mean(0) for p in ps]
    )


def mask(k):
    a = torch.zeros(24576, dtype=torch.bool)
    a[order[:k]] = True
    return a.view(16, 1536)


sizes = [1]
for name, pat, hold in [
    ("simple", "Today the {}", "Now the {}"),
    ("pp", "The {} within the city", "The {} along the path"),
]:
    for step in [29052, 29042]:
        m = Decoder(step)
        direction = m.w["ln_f.weight"] * (
            m.w["ff_out.weight"][enc(" is")[0]] - m.w["ff_out.weight"][enc(" are")[0]]
        )
        tr = sample(words[:96], pat)
        test = sample(words[96:], hold)
        if step == 29052:
            order, means = rank(tr)
            fit = tr[::1][:80]
            clean = measure(fit)
            empty = measure(fit, mask(0))
            trials = {}
            for k in [
                8,
                16,
                24,
                32,
                48,
                64,
                96,
                128,
                192,
                256,
                384,
                512,
                768,
                1024,
                1536,
                2048,
                2432,
            ]:
                f = ratio(measure(fit, mask(k)))[0]
                c = ratio(measure(fit, ~mask(k)))[0]
                trials[k] = [f, c]
            k = min(trials, key=lambda j: abs(trials[j][0] - 1) + abs(trials[j][1]))
            print(name, k, trials, flush=True)
            b = mask(k)
            gen = torch.Generator().manual_seed(62)
            randoms = [
                b.gather(
                    1,
                    torch.stack(
                        [torch.randperm(1536, generator=gen) for i in range(16)]
                    ),
                )
                for _ in range(3)
            ]
            write(
                name + "_relp_choices",
                dict(trials=trials, units=torch.nonzero(b).tolist(), k=k),
            )
        else:
            means = torch.stack([p.mean(0) for p in forward(tr, record=True)[1]])
        clean = measure(test)
        empty = measure(test, mask(0))
        f = measure(test, b)
        c = measure(test, ~b)
        rf = torch.stack([measure(test, a) for a in randoms]).mean(0)
        rc = torch.stack([measure(test, ~a) for a in randoms]).mean(0)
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
        print(name, step, k, r, flush=True)
        write(name + "_relp" + str(step), r)
