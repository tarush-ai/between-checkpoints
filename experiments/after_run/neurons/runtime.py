"""CUDA fragment. Only packet framing, file checks and transport use host memory."""

import base64
from collections import defaultdict
import torch.nn.functional as nn

assert __debug__ and sha(raw("wire.json")) == req["pins"]["schema"] == meta["schema"]
assert meta["binding"] == req["pins"]["binding"] and meta["access"] == req["pins"]["lock"]
assert len(vis) == 25265 and M == 23521 and len(timescope(1)) == 25164
assert t.equal(ok, T([x is not None for x in doc("provenance")], t.bool))
assert ids.is_cuda and req["mode"] in (
    "effects",
    "sample",
    "stream",
    "profile",
    "contrast",
    "contest",
    "micro",
    "position",
    "origins",
    "paircheck",
    "rematch",
    "spikepilot",
    "spikegrid",
    "spikeread",
    "link",
    "globalpair",
    "within",
    "variation",
    "matrix_sample",
    "matrix",
    "synthesis",
    "case",
)
core = t.load(io.BytesIO(raw("deploy")), weights_only=True, map_location=dev)["core"]
stage_limits = [0, 9685, 19369, 29053]
blocks = ids // 1536
members = [t.where(blocks == i)[0] for i in range(16)]
pad = t.stack([nn.pad(i, (0, 1536 - len(i)), value=M) for i in members])
wrong = t.cat([i.roll(1) for i in members])


def layered(z):
    return nn.pad(z, (0, 1))[..., pad]


def zscore(x, axis=0):
    return (x - x.mean(axis, keepdim=True)) / x.std(axis, unbiased=False, keepdim=True).clamp_min(1e-12)


def norm(x):
    return nn.normalize(x, dim=-1, eps=1e-24)


def cos(a, b):
    return (norm(a) * norm(b)).sum(-1)


def stackmap(v):
    return {name: t.stack([d[name] for d in v]) for name in v[0]}


def clock_stage(k):
    return int(k >= 9685) + int(k >= 19369)


def buffer(name):
    return t.frombuffer(bytearray(raw(name)), dtype=t.uint8).cuda()


def episode_clock():
    first = t.full((5, U), N, device=dev, dtype=I)
    for j in range(5):
        u, a, b = arr("tile-runs" + str(j), t.int32).view(-1, 6)[:, :3].long().T
        use = b - a >= 2
        assert mask[u].all() and ok[a].all() and ok[b].all()
        first[j].scatter_reduce_(0, u[use], a[use], reduce="amin")
    first = first[:, ids]
    assert (first.amin(0) == N).sum() == 8798
    return first


# Network-free packet writer. Only after fdatasync, readback and parent directory sync
# does a packet receive a note. The root supervisor independently checks the hash.
def durable(path, b):
    tmp = Path(".pending-" + path)
    with tmp.open("xb") as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    assert sha(tmp.read_bytes()) == sha(b)
    os.link(tmp, path)
    d = os.open(".", os.O_RDONLY)
    os.fsync(d)
    os.close(d)


def publish(name, table, summary):
    assert name.isalnum()
    fields = {}
    body = bytearray()
    for key, v in table.items():
        assert v.is_cuda and v.dtype in (I, t.int32, t.int16, t.float16, t.float32, F, t.uint8, t.bool)
        # Materialize only precomputed tensors. No host-side data reduction.
        payload = v.contiguous().cpu().numpy().tobytes()
        fields[key] = [str(v.dtype).split(".")[-1], list(v.shape), len(body), len(payload)]
        body.extend(payload)
        body.extend(bytes((-len(body)) % 8))
    header = json.dumps(fields, sort_keys=True).encode()
    # Lossless transport compression only. All computations on packet contents are CUDA operations.
    packet = zlib.compress(struct.pack("<I", len(header)) + header + body, 1)
    assert len(packet) < 130_000_000
    durable(name + ".bin", packet)
    note = clean(
        dict(
            name=name,
            summary=summary,
            hash=sha(packet),
            bytes=len(packet),
            peak=t.cuda.max_memory_reserved(),
            elapsed=clock() - begin,
        )
    )
    b = json.dumps(note, separators=(",", ":"), allow_nan=False).encode()
    assert len(b) < 180000
    durable("note" + name + ".json", b)
    tick("sealed " + name)


def loadpart(name):
    b = zlib.decompress(raw("parent" + name))
    n = struct.unpack_from("<I", b)[0]
    h = json.loads(b[4 : 4 + n])
    a = t.frombuffer(bytearray(b[4 + n :]), dtype=t.uint8).cuda()
    return {k: a[i : i + m].view(getattr(t, d)).view(shape) for k, (d, shape, i, m) in h.items()}


def ridge_test(x, y, train, test, penalty=0.01):
    x = x.double()
    y = y.double().reshape(len(x), -1)
    keep = x.isfinite().all(1) & y.isfinite().all(1)
    a = train & keep
    b = test & keep
    assert not (a & b).any()
    if a.sum() < max(30, 2 * x.shape[1]) or b.sum() < 12:
        return dict(train=a.sum(), test=b.sum(), score=None)
    scale = x[a].std(0).clamp_min(1e-8)
    z = (x - x[a].mean(0)) / scale
    target = y - y[a].mean(0)
    coef = t.linalg.solve(
        z[a].T @ z[a] + penalty * a.sum() * t.eye(z.size(1), device=dev, dtype=F), z[a].T @ target[a]
    )
    pred = z[b] @ coef
    loss = (target[b] - pred).square()
    return dict(
        train=a.sum(),
        test=b.sum(),
        mse=loss.mean(0),
        baseline=target[b].square().mean(0),
        zero=y[b].square().mean(0),
        skill=1 - div(loss.sum(), target[b].square().sum()),
        correlation=corr(pred, target[b]),
    )


def strata(x, where):
    return [dist(x[z]) for z in where]


def period_splits(dates):
    return [(dates < 9665, (dates >= 9705) & (dates < 19349)), (dates < 19349, dates >= 19389)]


def near(x, keep, top=4):
    i = t.where(keep & x.isfinite())[0]
    if not len(i):
        return i
    return i[x[i].argsort(descending=True, stable=True)[:top]]


def summarize(x):
    return t.stack([t.isfinite(x).sum(0), x.nanmean(0), x.abs().nanmean(0)])


def chart(title, legend, dates, curves, limit):
    # Coordinates, including physical W spacing, are computed on the GPU. Clip only for display.
    lines = []
    start = dates[0]
    x = 12 + 696 * (dates - start).double() / (dates[-1] - start).clamp_min(1)
    for v, color in zip(curves, ["#007966", "#d15d29", "#6050b2"]):
        keep = t.where(v.isfinite())[0]
        y = 108 - 99 * v.double().clamp(-limit, limit) / limit
        breaks = t.where(dates[keep].diff() != 1)[0] + 1
        pos = t.stack([x[keep], y[keep]], 1)
        pieces = t.tensor_split(pos, breaks.tolist())
        lines.append(
            dict(
                color=color,
                lines=[
                    " ".join("%.2f,%.2f" % (x0, y0) for x0, y0 in segment.tolist())
                    for segment in pieces
                    if len(segment) > 1
                ],
            )
        )
    return dict(title=title, legend=legend, paths=lines)
