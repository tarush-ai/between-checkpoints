"""CUDA-only shared analysis, independent of all model code."""

meta = doc("dataset")
assert __debug__ and sha(raw("wire.json")) == req["pins"]["schema"] == meta["schema"]
assert (
    meta["binding"] == req["pins"]["binding"] and meta["access"] == req["pins"]["lock"]
)
eligible = T(meta["availability"], t.bool).flatten()
assert eligible.sum() == 23521 and eligible[24407] and not t.is_grad_enabled()
put("job.json", json.dumps(req).encode())
tick("ready")
sealed = []
charged = 0


def reserve(name, size):
    global charged
    charged += size + 200000
    assert (
        charged < req["quota"] and name not in sealed
    )
    assert not (Path.cwd() / "stop").exists()
    sealed.append(name)


U = 1367
axis = T([315, 343, 270], I)
trio = t.isin(ar(384), axis)
small = ~t.isin(ar(384), T([315, 343, 270, 65, 332, 131, 248], I))


def unit(x):
    return nn.normalize(x, dim=-1)


def center(x):
    return x - x.mean(0)


def dot(x, y):
    return (x * y).sum(-1)


def scale(x, a):
    return x * a[..., None]


def norm(x):
    return x.norm(dim=-1)


def pool(x, y):
    return div((x * y).sum(), x.square().sum())


def freq(q):
    return q.double().mean()


def rng(n=619801):
    return t.Generator(device=dev).manual_seed(n)


def perm(n, r):
    return t.randperm(n, generator=r, device=dev)


def samples(n):
    return t.randint(n, (2048, n), generator=rng(297), device=dev)


def interval(x):
    return t.quantile(x, T([0.025, 0.975]))


def detail(x):
    x = x.double()
    return dict(
        mean=x.mean(),
        q=t.quantile(x, T([0, 0.05, 0.5, 0.95, 1])),
        pos=(x > 0).sum(),
        ci=interval(x[samples(len(x))].mean(1)),
    )


def combine(groups, x):
    return (groups @ x.double().reshape(128, -1)).view(len(groups), *x.shape[1:])


def masks(types, first, trim):
    return [t.ones_like(first), first, trim]


def means(x, ms):
    return t.stack([x[m].double().mean(0) for m in ms])


def summary_effect(row, groups):
    v = combine(groups, row["gain"])
    return dict(
        type=detail(v),
        host=row["gain"].mean(),
        kl=combine(groups, row["klGain"]).mean(),
        rank=combine(groups, row["rankGain"]).mean(),
        freeCost=combine(groups, row["cost"]).mean(),
    )


def brief(row, groups, ms):
    a = row["da"]
    return dict(
        focal=means(row["z"], ms),
        terminal=means(row["outE"], ms),
        gain=summary_effect(row, groups),
        step=means(a, ms),
        slope=t.stack([pool(a[m], row["z"][m]) for m in ms])
        if a.norm() > 1e-5 * row["norm"].norm()
        else None,
        rms=combine(groups, row["dr"]).mean(),
        overlap=combine(groups, row["nnRatio"]).median(),
    )


def curve(a, b, ms):
    den = a["dose"] - b["dose"]
    return {
        key: means((a[key] - b[key]) / den, ms)
        for key in ("z", "truth", "pred", "outE", "outF", "focusF")
    }


def getms(p):
    return masks(p["types"], p["first"], p["trim"])


def label(tag, q, sign):
    return tag + str(q) + ("p" if sign == 1 else "m")


def unpack(packet):
    return {
        k.split("__")[0]: {
            n.split("__")[1]: v
            for n, v in packet.items()
            if n.startswith(k.split("__")[0] + "__")
        }
        for k in packet
        if k.endswith("__gain")
    }
