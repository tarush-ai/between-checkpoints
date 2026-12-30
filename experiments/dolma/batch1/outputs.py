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


for step in [29052, 29042]:
    m = Decoder(step)
    w = m.layer(15, "ff_out").T
    U = m.w["ff_out.weight"] * m.w["ln_f.weight"]
    if step == 29052:
        x, p = extract(panel()[32:160, :63])
        norm = w.norm(dim=1)
        var = torch.cat([F.linear(U, b).var(0) for b in w.split(128)])
        high = norm >= norm.quantile(0.9)
        ordinary = torch.where(~high & (var > var.quantile(0.1)))[0]
        controls = ordinary[
            torch.randperm(len(ordinary), generator=torch.Generator().manual_seed(759))[
                :20
            ]
        ].tolist()
        # fixed residual length, signed along the unit's output vector.
        dose = float(x.norm(dim=1).median() * 0.10)
        ranking = (x.mean(0) @ F.normalize(w).T).abs() / (var.sqrt() / norm)
        candidates = ranking.masked_fill(~high, -torch.inf).topk(12).indices.tolist()
        scan = []
        for u in candidates + [239]:
            sign = int(torch.sign(x.mean(0) @ w[u]))
            z = enttest(x[:64], u, dose * sign).mean(0)
            scan.append(
                [
                    u,
                    sign,
                    *z.tolist(),
                    float(norm[u]),
                    float(var[u]),
                    float((var < var[u]).float().mean()),
                ]
            )
        print("scan", scan, flush=True)
        chosen = sorted(
            scan, key=lambda row: row[4] * row[6] if row[2] > 0 else -1, reverse=True
        )[:3]
        if not any(row[0] == 239 for row in chosen):
            chosen.append(scan[-1])
        units = []
        for name, idx in classes.items():
            d = U[idx].mean(0) - U.mean(0)
            score = (p * (w @ d) * rms(x)).mean(0)
            for sign in [1, -1]:
                u = int((sign * score).argmax())
                units.append((name, u, sign))
        for u, sign in [(203, 1), (1013, -1)]:
            if ("years", u, sign) not in units:
                units.append(("years", u, sign))
        write(
            "output_choices",
            dict(
                controls=controls,
                classes=classes,
                scan=scan,
                chosen=chosen,
                dose=dose,
                units=units,
            ),
        )
        print(units, flush=True)
    x, p = extract(fresh()[512:768, :63])
    res = {}
    for name, u, sign in units:
        idx = classes[name]
        mat = U[idx] - U.mean(0)

        def diff(direction):
            zero = x - p[:, u, None] * direction
            return F.linear(x * rms(x) - zero * rms(zero), mat)

        delta = diff(w[u])
        ctrl = torch.stack(
            [diff(w[j] * w[u].norm() / w[j].norm()) for j in controls]
        ).mean(0)
        a = delta.mean(1)
        b = ctrl.mean(1)
        r = dict(
            intact_minus_zero=ci(a, 0.05 / len(units)),
            control=ci(b),
            oriented_excess=ci(sign * (a - b), 0.05 / len(units)),
            members=float((delta.mean(0) * sign > 0).float().mean()),
            activation=ci(p[:, u]),
            positive=float((p[:, u] > 0).float().mean()),
            weight=float((mat @ w[u]).mean()),
            skew=float(stored["skew"][u]),
            kurt=float(stored["kurt"][u]),
        )
        print(step, name, u, r, flush=True)
        res[name + str(u)] = r
    write("classes" + str(step), res)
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
            print(step, u, r["actual"], r["excess"]["mediated"], flush=True)
            res[u] = r
    write("entropy" + str(step), res)
