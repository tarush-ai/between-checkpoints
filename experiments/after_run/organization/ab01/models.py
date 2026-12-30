"""Forward calendar holdouts. Every fit, scoring fold and permutation on CUDA."""


def run_population():
    p = loadpart("allaxes")
    x = p["features"].double()
    d = p["day"]
    assert x.shape == (101, 16, 384, 13)
    valid = (d.diff() == 240) & (gaps[d].diff() == 0)
    i = t.where(valid)[0]
    z = x[..., 1].log1p()
    delta = z.diff(dim=0)
    past = t.cat([t.zeros_like(z[:1]), delta])
    has = t.cat([valid.new_zeros(1), valid])[:, None, None].expand_as(z)
    base = p["base"].double()[:, :, None].expand_as(z)
    when = d[:, None, None].expand_as(z)
    depth = ar(16)[None, :, None].expand_as(z)
    coords = ar(384)[None, None, :].expand_as(z)
    raw = t.stack(
        [
            z,
            x[..., 0].log1p(),
            base.log(),
            x[..., 4].sqrt(),
            x[..., 3].sqrt(),
            x[..., 6].log1p(),
            x[..., 5].log1p(),
            *x[..., 7:10].sqrt().unbind(-1),
        ],
        -1,
    )
    X = t.stack(
        [
            z,
            base.log(),
            x[..., 4].sqrt(),
            t.where(has, past, 0),
            has.double(),
            when / N,
            depth / 15,
        ],
        -1,
    )
    # Target log ratio innovation, times excluded from visible support never create edges.
    dates = when[i].flatten()
    layers = depth[i].flatten()
    axis = coords[i].flatten()
    y = delta[i].flatten()
    data = X[i].flatten(0, 2)
    features = raw[i].flatten(0, 2)
    assert t.isfinite(features).all()

    def predict(design, train):
        a = design[train]
        mean = a.mean(0)
        f = (design - mean) / a.std(0).clamp_min(1e-7)
        b = f[train]
        target = y[train]
        beta = t.linalg.solve(
            b.T @ b + len(b) * 0.001 * t.eye(b.size(1), device=dev, dtype=F),
            b.T @ (target - target.mean()),
        )
        return f @ beta + target.mean()

    def clusters(f, train, n, seed):
        a = f[train]
        cent = (
            a[t.randperm(len(a), device=dev, generator=g)[:n]]
            if seed
            else a[a[:, 0].argsort()[((ar(n) + 0.5) * len(a) / n).long()]]
        )
        for _ in range(18):
            hot = nn.one_hot(t.cdist(a, cent).argmin(1), n).double()
            cent = t.where(
                hot.sum(0)[:, None] > 0,
                (hot.T @ a) / hot.sum(0)[:, None].clamp_min(1),
                cent,
            )
        return t.cdist(f, cent).argmin(1)

    def trial(cut, stop, split):
        train = dates + 240 < cut
        test = (dates >= cut) & (dates + 240 < stop)
        if split == 1:
            train &= layers % 4 != 1
            test &= layers % 4 == 1
        if split == 2:
            train &= ~t.isin(axis, axes)
            test &= t.isin(axis, axes)
        assert train.sum() > 100 and test.sum() > 0
        f = (features - features[train].mean(0)) / features[train].std(0).clamp_min(
            1e-8
        )
        gram = f[train].T @ f[train]
        pcs = f @ t.linalg.eigh(gram).eigenvectors[:, -3:]
        pred = [
            t.zeros_like(y),
            predict(data, train),
            predict(t.cat([data, pcs], 1), train),
        ]
        # Training-only shrunken coordinate innovation, with no coefficient for held channels.
        residual = y - pred[2]
        cnt = t.bincount(axis[train], minlength=384)
        offset = t.zeros(384, device=dev, dtype=F).index_add_(
            0, axis[train], residual[train]
        ) / (cnt + 20)
        pred.append(pred[2] + offset[axis])
        stability = []
        for n in range(1, 6):
            label = clusters(f, train, n, 0)
            rival = clusters(f, train, n, 1)

            def expansion(l):
                flag = nn.one_hot(l, n).double()
                return t.cat([data, flag, flag * data[:, :1], flag * data[:, 2:3]], 1)

            pred.append(predict(expansion(label), train))
            z1, z2 = label[test], rival[test]
            orders = t.randperm(len(z1), device=dev, generator=g)
            a = z1 == z1[orders]
            b = z2 == z2[orders]
            stability.append(
                t.stack(
                    [(a == b).double().mean(), a.double().mean(), b.double().mean()]
                )
            )
        shuffled = y[train][t.randperm(int(train.sum()), device=dev, generator=g)]
        a = data[train]
        a0 = (data - a.mean(0)) / a.std(0).clamp_min(1e-7)
        b = a0[train]
        pred.append(
            a0
            @ t.linalg.solve(
                b.T @ b + len(b) * 0.001 * t.eye(b.size(1), device=dev, dtype=F),
                b.T @ (shuffled - shuffled.mean()),
            )
            + shuffled.mean()
        )
        errors = (t.stack(pred, 1)[test] - y[test, None]).square()
        ix = dates[test].unique(return_inverse=True)
        per = (
            t.zeros((len(ix[0]), errors.size(1)), device=dev, dtype=F).index_add_(
                0, ix[1], errors
            )
            / t.bincount(ix[1])[:, None]
        )
        return dict(
            mse=errors.mean(0),
            byDate=per,
            testDays=ix[0],
            stability=t.stack(stability),
            support=t.stack([train.sum(), test.sum()]),
        )

    rows = {}
    for cut, stop in [(9685, 19369), (19369, N)]:
        for fold in range(3):
            r = trial(cut, stop, fold)
            label = "f" + str(cut) + "s" + str(fold)
            rows.update({label + k: v for k, v in r.items()})
    publish(
        "forecast", rows, {k: v for k, v in rows.items() if not k.endswith("byDate")}
    )
    sel = T([315, 343, 270, 65, 332, 131, 248, 193], I)
    over = x[:, :, :, 2] > 0.5
    peak = x[..., 1].amax(0)
    first = t.where(over, d[:, None, None], N).amin(0)
    count = over.sum(0)
    history = t.stack(
        [count, first, peak, x[-1, :, :, 1], x[..., 7:10].amax((0, 3))], -1
    )
    ix = t.where((peak >= 30).any(0))[0]
    z = x[:, :, sel, 1]
    similarity = corr(z.log1p().flatten(0, 1), z[:, :, :1].log1p().flatten(0, 1))
    publish(
        "neighbors",
        dict(history=history, days=d, channels=sel, traces=x[:, :, sel], gaps=~valid),
        dict(
            axes=ix,
            exceed=count[:, ix].max(0).values,
            blocks=(count[:, ix] > 0).sum(0),
            peak=peak[:, ix].max(0).values,
            correlation=similarity,
            selected=sel,
            B6=history[6, sel],
            B13=history[13, sel],
            days=d[i],
        ),
    )
