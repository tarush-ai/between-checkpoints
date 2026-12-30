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


import itertools

sizes = [1]


def frames(nouns, starts):
    return torch.cat([sample(nouns, start + " the {}") for start in starts])


sizes = list(json.load(open("simple_relp_choices.json"))["trials"])
sizes = list(map(int, sizes))
orig = ratio


def bounds(v):
    a = (v - empty).mean(1)
    b = (clean - empty).mean(1)
    r = a.mean() / b.mean()
    return ci(r + (a - r * b) / b.mean(), 0.05 / (2 * len(sizes)))


for step in [29052, 29042]:
    m = Decoder(step)
    direction = m.w["ln_f.weight"] * (
        m.w["ff_out.weight"][enc(" is")[0]] - m.w["ff_out.weight"][enc(" are")[0]]
    )
    tr = frames(words[:64], ["Recently", "Sometimes", "Currently"])
    if step == 29052:
        order, means = rank(tr)
        assert (
            torch.nonzero(mask(128)).tolist()
            == json.load(open("robust_choices.json"))["units"]
        )
        write("curve_order", [divmod(j, 1536) for j in order[: max(sizes)].tolist()])
        gen = torch.Generator().manual_seed(760)
        perm = torch.stack([torch.randperm(1536, generator=gen) for i in range(16)])
    else:
        means = torch.stack([p.mean(0) for p in forward(tr, record=True)[1]])
    test = frames(words[96:], ["Still"])
    clean = measure(test)
    empty = measure(test, mask(0))
    res = dict(clean=ci(clean), gap=ci((clean - empty).mean(1)))
    for k in sizes:
        b = mask(k)
        ctl = b.gather(1, perm)
        f, c, rf, rc = [measure(test, v) for v in [b, ~b, ctl, ~ctl]]
        res[k] = dict(
            f=bounds(f),
            c=bounds(c),
            random_f=bounds(rf),
            random_c=bounds(rc),
            adv_f=bounds(f - rf + empty),
            adv_c=bounds(rc - c + empty),
        )
        print(step, k, res[k]["f"], res[k]["c"], flush=True)
    write("curve" + str(step), res)
