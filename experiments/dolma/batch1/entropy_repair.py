from common import *

stored = np.load(raw / "output29052.npz")
years = [
    i
    for i, w in enumerate(vocab)
    if w.strip().isascii()
    and w.strip().isdigit()
    and len(w.strip()) == 4
    and 1700 <= int(w.strip()) <= 2050
]
assert years == stored["subset"].tolist()
classes = {
    "years": years,
    "digits": [
        i
        for i, w in enumerate(vocab)
        if len(w.strip()) == 1 and w.strip() in "0123456789"
    ],
}


def extract(ids):
    p = []

    def obs(i, old, x, act, *args):
        if i == 15:
            p.append(act[:, -1].clone())

    return torch.cat([m(b, obs)[:, -1] for b in ids.split(16)]), torch.cat(p)


def entropy(logits):
    lp = logits.log_softmax(1)
    return -(lp.exp() * lp).sum(1)


def enttest(x, unit, dose):
    dx = dose * F.normalize(w)[unit]
    y = x + dx
    base = m.logits(x)
    new = m.logits(y)
    fixed = F.linear(y * rms(x), U)
    clean = entropy(base)
    total = entropy(new) - clean
    direct = entropy(fixed) - clean
    top = base.topk(10).indices
    after = new.topk(10).indices
    keep = (top[:, :, None] == after[:, None, :]).any(2).float().mean(1)
    return torch.stack(
        [
            total,
            direct,
            total - direct,
            total * 0.5 - direct,
            keep,
            (top[:, 0] == after[:, 0]).float(),
            rms(x).flatten() / rms(y).flatten() - 1,
        ],
        1,
    )


def summary(z, n):
    return dict(
        zip(
            [
                "total",
                "fixed",
                "mediated",
                "half_minus_fixed",
                "overlap",
                "top1",
                "scale",
            ],
            ci(z, 0.05 / n),
        )
    )


choice = json.loads((D / "output_choices.json").read_text())
dose = choice["dose"]
controls = choice["controls"]
for step in [29052, 29042]:
    m = Decoder(step)
    w = m.layer(15, "ff_out").T
    U = m.w["ff_out.weight"] * m.w["ln_f.weight"]
    if step == 29052:
        x, p = extract(panel()[32:160, :63])
        norm = w.norm(dim=1)
        var = torch.cat([F.linear(U, b).var(0) for b in w.split(128)])
        per = var / norm.square()
        scan = []
        for u in torch.where(norm >= norm.quantile(0.9))[0].tolist():
            sign = int(torch.sign(x.mean(0) @ w[u]))
            z = enttest(x, u, dose * sign).mean(0)
            scan.append(
                [
                    u,
                    sign,
                    *z.tolist(),
                    float(norm[u]),
                    float(var[u]),
                    float((per < per[u]).float().mean()),
                ]
            )
        chosen = sorted(
            [r for r in scan if r[2] > 0 and r[5] > 0], key=lambda r: r[6], reverse=True
        )[:3]
        print(chosen, flush=True)
        write("repair_choices", dict(chosen=chosen, scan=scan))
    x, p = extract(fresh()[768:1024, :63])
    res = {}
    for sign in set(row[1] for row in chosen):
        ctrl = torch.stack([enttest(x, j, dose * sign) for j in controls]).mean(0)
        for u, s, *_ in chosen:
            if s != sign:
                continue
            z = enttest(x, u, dose * sign)
            r = dict(
                actual=summary(z, len(chosen)),
                control=summary(ctrl, len(chosen)),
                excess=summary(z - ctrl, len(chosen)),
            )
            print(step, u, r["actual"], r["excess"]["overlap"], flush=True)
            res[u] = r
    write("repair" + str(step), res)
