"""Type grouping, training-only covariates and full Reference qualification."""


def rms(x):
    return x * t.rsqrt(x.square().mean(-1, True) + 1e-6)


def radius(x):
    return (x.square().mean(-1) + 1e-6).sqrt()


def reader(x, R):
    raw = x @ R.T
    return raw / radius(x)[:, None]


def scalar(x, R, L):
    u, g = reader(x, R).unbind(1)
    return L * u * nn.silu(g)


def gradient(x, R, L):
    r = radius(x)
    u, g = reader(x, R).unbind(1)
    sig = g.sigmoid()
    up = scale(R[0], g * sig)
    gate = scale(R[1], u * sig * (1 + g * (1 - sig)))

    def part(v):
        return scale(v - scale(x, dot(v, x) / (384 * r.square())), L / r)

    return part(up), part(gate)


def bounded(z, want, x, R, L):
    # Absolute conditioning of the two FP32 dot products before the product.
    a, b = (reader(x.abs(), R.abs())).unbind(1)
    u, g = reader(x, R).abs().unbind(1)
    bound = 3e-5 * (1 + want.abs()) + 2e-6 * L * (a * g + b * u)
    assert ((z - want).abs() <= bound).all(), "independent product"
    return (z - want).abs()


def panel(w, hosts, block, edit=None):
    x = w["wte.weight"][hosts]
    if edit is not None:
        code = raw("m22block").split(b"def teacher(")[0]
        target = b"    up,gate="
        assert code.count(target) == 1

        def inject(h):
            old = h[:, 0].clone()
            assert t.equal(old, edit[0])
            h = h.clone()
            h[:, 0] = edit[1]
            if edit[2]:
                h[:, 0] = old
            return h

        scope = {"inject": inject}
        exec(
            compile(
                code.replace(target, b"    if i==15: h=inject(h)\n" + target),
                "b15_only",
                "exec",
            ),
            scope,
        )
        block = scope["block"]
    for i in range(16):
        if i == 15:
            b14 = x[:, 0].clone()
        x, n, h, _, _, up, gate = block(w, i, x, record=True)
    assert x.dtype == t.float32
    return dict(
        b14=b14,
        h=h[:, 0].clone(),
        n=n[:, 0].clone(),
        y=x[:, 0].clone(),
        factors=t.stack([up[:, :2, U], gate[:, :2, U], n[:, :2, U]], -1),
        logits=readout(w, x),
    )


def readout(w, y):
    z = nn.linear(rms(y) * w["ln_f.weight"], w["ff_out.weight"])
    assert z.size(-1) == 50304 and z.isfinite().all()
    return z


def assign(hosts):
    starts = hosts[:, 0]
    types, idx = t.unique(starts, sorted=True, return_inverse=True)
    assert len(types) == 97
    members = ar(97)[:, None] == idx
    groups = members.double() / members.sum(1, True)
    reps = members.long().argmax(1)
    first = t.isin(ar(128), reps)
    fold = perm(97, rng()) % 5
    assert t.equal(starts[reps][idx], starts)
    return dict(types=idx, groups=groups, reps=reps, first=first, fold=fold[idx])


def design(p, x, e, s):
    r = rng(619802)
    idx, fold, rep = p["types"], p["fold"], p["reps"]
    a = x @ e
    z = x - scale(e, a)
    d = dict(v=t.empty_like(x), shuffle=t.empty_like(x))
    for k in ["near", "random", "i", "jn", "jr"]:
        d[k] = t.empty_like(idx)
    for k in ["sd", "nn", "mu", "sdProd"]:
        d[k] = t.empty_like(a)
    for f in range(5):
        train = rep[fold[rep] != f]
        test = rep[fold[rep] == f]
        train = train[perm(len(train), r)]
        test = test[perm(len(test), r)]
        t0 = center(a[train])
        b = center(z[train])
        v = t0 @ b / t0.square().sum()
        fake = t0[perm(len(train), r)] @ b / t0.square().sum()
        first = ar(len(test)) % 8
        ii = train[first]
        delta = (a[ii, None] - a[train]).abs().masked_fill(ii[:, None] == train, t.inf)
        nn0 = t.cdist(x[test], x[train]).amin(1)
        assert nn0.min() > 0
        for k, val in dict(
            near=train[(a[test, None] - a[train]).abs().argmin(1)],
            random=train[: len(test)],
            i=ii,
            jn=train[delta.argmin(1)],
            jr=train[first + 8],
            nn=nn0,
            sd=t0.std().expand(len(test)),
            mu=s[train].mean().expand(len(test)),
            sdProd=s[train].std().expand(len(test)),
            v=v.expand(len(test), 384),
            shuffle=(unit(fake) * v.norm()).expand(len(test), 384),
        ).items():
            d[k][test] = val
    d = {k: v[rep[idx]] for k, v in d.items()}
    for k in ["near", "random", "i", "jn", "jr"]:
        assert (fold[d[k]] != fold).all()
    assert (d["i"] != d["jn"]).all() and (d["i"] != d["jr"]).all()
    assert (d["v"] @ e).abs().max() < 1e-9
    return d


def leverage(x, p):
    x = x[:, trio].double()
    share = norm(center(x)).square()
    share = share / share.sum()
    m = p["exception"]
    avg = x[~m].mean(0)
    return t.stack(
        [
            share[m].sum(),
            norm(x[m]).mean() / norm(avg),
            share.max(),
            share.topk(13).values.sum(),
            (x[m].mean(0) @ avg) / avg.square().sum(),
        ]
    )


def geometry(w, p, hosts, k):
    writer = w["blocks.15.ff_out.weight"][:, U].double()
    L = writer[trio].norm()
    e = writer * trio / L
    f = unit(writer * ~trio)
    ratio = writer[~trio].norm() / L
    close(writer, L * (e + ratio * f))
    R = (
        t.stack([a[U] for a in w["blocks.15.ff_proj.weight"].chunk(2)]).double()
        * w["blocks.15.ff_norm.weight"].double()
    )
    x = p["h"].double()
    a = x @ e
    s = p["n"][:, U].double()
    v = gradient(x, R, L)
    grad = sum(v)
    A = grad @ e
    B = (grad @ f) * ratio
    full = (grad @ unit(writer)) * writer.norm() / L
    close(A + B, full)
    z = scalar(x, R, L)
    err = bounded(s * L, z, x, R, L)
    p.update(
        writer=writer,
        e=e,
        f=f,
        L=L,
        ratio=ratio,
        R=R,
        x=x,
        a=a,
        s=s,
        z=z,
        grad=grad,
        gradUp=v[0],
        A=A,
        B=B,
        baselineError=err,
    )
    obs = pool(center(a), center(z))
    if k == 29052:
        old = loadpart("anchor29052")
        assert t.equal(p["factors"], old["factors15"])
        close(t.stack([A, B, full]), old["slopes15"][:, :, 4] - 1)
        close(obs, old["response15"][0, 0])
        assert (
            abs(obs + 1.01648) < 1e-4
            and abs(A.mean() - 1.04209) < 1e-4
            and abs(B.mean() + 1.27714) < 1e-4
            and abs(L.square() / writer.square().sum() - 0.8561) < 1e-4
        )
    assert t.equal(p["n"][p["reps"][p["types"]]], p["n"])
    prev = loadpart("influence")
    assert t.equal(hosts[prev["selection"], 0], prev["type"])
    exception = hosts[:, 0] == prev["type"][0]
    assert exception.sum() == 1
    p.update(
        trim=norm(center(x[:, trio])).argsort().argsort() < 115,
        exception=exception,
        unusual=hosts[:, 0] == prev["type"][1],
    )
    p.update(design(p, x, e, s))
    p["leverage"] = t.stack([leverage(p[key], p) for key in ["b14", "h", "y"]])
    p["schedule"] = T([k, k in req["restarts"], k == 29052], I)
    ms = getms(p)
    return dict(
        W=k,
        share=L.square() / writer.square().sum(),
        k=ratio,
        obs=obs,
        abc=means(t.stack([A, B, full], 1), ms),
        maxZerror=err.max(),
        leverage=p["leverage"],
        sd=dist(p["sd"]),
        schedule=p["schedule"],
    )
