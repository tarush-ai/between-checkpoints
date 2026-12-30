"""CUDA worker fragments. Read once, keep unreduced data inside the role."""

import itertools

mode = req["mode"]
small_run = req["profile"] == "balanced"
wire = doc("wire")
rates = arr("rates", F)
dep = t.load(io.BytesIO(raw("deploy")), map_location=dev, weights_only=True)
short = t.load(io.BytesIO(raw("short")), map_location=dev, weights_only=True)[
    "X32sites"
]
copybank = dep["core"]["copy"]
nlabel = dep["monitor"]["source"][:64, -1].long()
assert t.equal(short["ids"][:64], dep["monitor"]["N"][:64]) and (nlabel < 50280).all()
assert short["layout"] == "X32sites" and t.equal(short["b_ix"], ar(32) + 128)
assert t.equal(short["ids"][64:128:2, :31], short["ids"][65:128:2, :31])
oo, aa, rr0, kk0 = [(ar(32) >> i) & 1 for i in (3, 2, 1, 0)]
assert t.equal(short["gold"][:32], aa ^ kk0 ^ (oo * rr0))
assert t.equal(
    short["ids"][128 + ar(32), 21 + 4 * (kk0 ^ ((1 - rr0) * oo))],
    short["options"][64 + ar(32), short["gold"][:32].long()],
)
assert eligible[T([1430 + 1536, 1536 + 396, 1536 + 809, 7 * 1536 + 439], I)].all()
assert eligible[T([2944, 1536 + 314, 1536 + 399, 3072 + 1205, 24232, 24407], I)].all()
assert allowed[5, T([1319, 1338, 449, 565], I)].all()


def eye(n):
    return t.eye(n, dtype=F, device=dev)


def cat(x):
    return t.cat(list(x))


def stack(x):
    return t.stack(list(x))


def as64(x):
    return x.to(F)


def held(a):
    return a[fold >= 3]


def packed():
    x = t.zeros((248, 37), device=dev, dtype=I)
    x[:192, :32] = short["ids"]
    x[192:224] = copybank["ids"]
    x[224:, :36] = dep["core"]["natural"]["ids"]
    return x


def project(w, x, den=None):
    z = rms(x) if den is None else x / den[..., None]
    return (z * w["ln_f.weight"].to(x.dtype)) @ w["ff_out.weight"].to(x.dtype).T


def margin(z, opts):
    return (z.gather(-1, opts[..., 0:1]) - z.gather(-1, opts[..., 1:2])).squeeze(-1)


def ce(z, y):
    return z.logsumexp(-1) - z.gather(-1, y[..., None]).squeeze(-1)


def pass_to(w, x, b):
    for l in range(b, 16):
        x = block(w, l, x)
    return x


def residuals(w, b, x, edit):
    # All arms from the same clean cache. Edit is [batch,length,width].
    return tail(w, b, x + edit.to(x.dtype))


def damage(z, z0, y):
    return ce(z, y) - ce(z0, y)


def nonlinear(w, x, y, options=None):
    # x is [clean,A,B,joint] at the last residual.
    a, b, c, d = x.double()

    def test(frozen):
        z = project(w, x.double(), radius(a)[None] if frozen else None)
        z0, za, zb, zab = z
        zadd = za + zb - z0
        err = zab - zadd
        q = ce(z, y.expand(z.shape[:2]))
        soft = ce(zadd, y) - q[1] - q[2] + q[0]
        extra = q[3] - ce(zadd, y)
        measured = q[3] - q[1] - q[2] + q[0]
        close(measured, soft + extra, 1e-8)
        return join2(
            measured,
            soft,
            extra,
            err.std(-1, unbiased=False),
            margin(err, options) if options is not None else err.abs().amax(-1),
        )

    return stack([test(False), test(True)])


def cleanobs(k):
    f, h = inputs["obs" + str(k)]
    data = bytearray(os.pread(f, h["size"], 0))
    assert len(data) == h["size"] and sha(data) == h["sha256"] == provenance[k][2]
    spec = wire["update" if k else "zero"]
    r = spec["header"]["offset"]
    l = struct.unpack_from("<I", data, r)[0]
    header = json.loads(data[r + 4 : r + 4 + l])
    assert header["step"] == k and header["post"] == k and not header["O"]
    assert header["binding"] == meta["binding"] and header["schema"] == meta["schema"]
    assert header["present"] == [True] * 5
    assert header["pre"] == (k - 1 if k else None) and header["mode"] == "P5"
    if k:
        loc = spec["T"]["offset"]
        n = struct.unpack_from("<I", data, loc)[0]
        hist = json.loads(data[loc + 4 : loc + 4 + n])
        assert hist["accepted"] and hist["after"] == k and hist["before"] == k - 1
        assert (
            hist["T_l"]["cursor"] == 96 * k
            and hist["T_l"]["tokens"] == 196608 * k
            and header["present"] == [True] * 5
        )
    a = t.frombuffer(data, dtype=t.uint8).to(dev)

    def field(n):
        w = spec[n]
        dt = dict(f32=t.float32, i64=I, u32=t.int32, bool8=t.uint8, bytes=t.uint8)[
            w["dtype"]
        ]
        return a[w["offset"] : w["offset"] + w["bytes"]].view(dt).reshape(w["shape"])

    return field


def targets(g):
    # Legacy has 147456 training floats except at genesis.
    clean = g("legacy")[-147512:-147480].double()
    assert clean.shape == (32,)
    return clean


def summary_delta(y, noise=0.0, margin0=0.001):
    y = y.double().flatten()
    a = y.isfinite()
    z = y[a]
    if not len(z):
        return dict(n=0, unresolved=len(y))
    err = t.broadcast_to(t.as_tensor(noise, dtype=F, device=dev), y.shape)[a]
    assert err.isfinite().all()
    primary = t.maximum(5 * err, T(margin0).expand_as(z))
    relative = 0.01 * rms0(z)
    rows = []
    for gate in [t.maximum(5 * err, T(margin0 * q)) for q in (0.5, 1, 2)] + [
        t.maximum(5 * err, relative),
        5 * err,
    ]:
        m = z.abs() > gate
        rows.append(
            stack([(z > gate).sum(), (z < -gate).sum(), (~m).sum(), z[m].abs().sum()])
        )
    return dict(
        n=len(z),
        invalid=len(y) - len(z),
        mean=z.mean(),
        q=quant(z),
        mass=z.abs().sum(),
        thresholds=stack(rows),
        bounds=stack([(z > primary).sum() / len(y), 1 - (z < -primary).sum() / len(y)]),
        omitLargest=(z.sum() - z[z.abs().argmax()]) / max(1, len(z) - 1),
    )


def writes(a, b):
    # ... x site x unit x 384
    old, now = a.double(), b.double()
    d = now - old
    return join2(norm(now) - norm(old), dot(d, unit(old)), norm(d))


def match(a, metric, n=1):
    dist0 = t.cdist(zscore(metric).nan_to_num()[a], zscore(metric).nan_to_num())
    dist0[:, a] = t.inf
    z = dist0.topk(n, largest=False)
    return z.indices, z.values


def cuda_digest(a):
    # Transport only. This is a commitment to exact tensor bytes.
    return sha(a.contiguous().cpu().numpy().tobytes())


def report(key, table, wave, result, controls, **extra):
    stepcheck()
    publish(key, table, dict(wave=wave, result=result, controls=controls, **extra))


def temporal(a, threshold):
    if len(a) < 3:
        return dict(supported=False, n=len(a))
    b = a.flatten(1).double()

    def identify(x):
        pre = x[1:-1] - x[:-2]
        post = x[1:-1] - x[2:]
        return (pre * post > 0) & (t.minimum(pre.abs(), post.abs()) > threshold)

    base = identify(b)
    ix = ar(len(b))[1:-1:3]
    rows = []
    for fac in (0.5, 1, 2, 4):
        x = b.clone()
        x[ix] += threshold * fac * t.where(ar(b.shape[1]) % 2 == 0, 1.0, -1.0)
        alt = identify(x)
        rows.append(
            stack(
                [
                    alt[ix - 1].double().mean(),
                    base[ix - 1].double().mean(),
                    alt[(ix - 1 + 1) % (len(b) - 2)].double().mean(),
                ]
            )
        )
    return dict(
        supported=True,
        events=base.sum(),
        opportunities=base.numel(),
        planted=stack(rows),
        qualified=bool((rows[-1][0] >= 0.8) & (rows[-1][1] <= 0.05)),
    )
