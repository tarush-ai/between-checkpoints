from measure import torch, np, device, cache, json, save
from collections import Counter
from scipy.stats import spearmanr


def features(ids):
    v = json.loads((cache / "vocab.json").read_text())
    words = [s.strip().lower() for s in v]
    count = Counter(words)
    freq = Counter(words[i] for i in ids.cpu().flatten().tolist())
    labels = [w for w, n in freq.most_common() if n > 3000 and count[w] > 3]
    sets = [[i for i, w in enumerate(words) if w == s] for s in labels]
    top = ids.flatten().bincount().topk(64).indices.tolist()
    feats = sets + [[i] for i in top]
    lut = torch.zeros(len(v), len(feats), device=device, dtype=torch.bool)
    for j, group in enumerate(feats):
        lut[group, j] = True
    return feats, lut, len(sets)


def labels(ids, lut, lag):
    x = lut[ids]
    if lag:
        x = x.roll(1, 1)
        x[:, 0] = False
    return x.flatten(0, 1)


def vr(x, y):
    x = x.double()
    y = y.double()
    n = len(x)
    n1 = y.sum(0)[:, None]
    n0 = n - n1
    z = y.T @ x
    zz = y.T @ x.square()
    a = (zz - z.square() / n1) / (n1 - 1)
    b = (x.square().sum(0) - zz - (x.sum(0) - z).square() / n0) / (n0 - 1)
    return 1 - (a * n1 + b * n0) / n / x.var(0)


def mi(p):
    def ent(x):
        return -(x * x.clamp_min(1e-9).log() + (1 - x) * (1 - x).clamp_min(1e-9).log())

    return ent(p.mean(0)) - ent(p).mean(0)


def early(m, x):
    h = m.w["wte.weight"][x]
    for i in range(7):
        w = lambda name: m.layer(i, name)
        from decoder import rms, F

        q, k, v = [
            a.reshape(len(x), -1, 12, 32).transpose(1, 2)
            for a in F.linear(h * rms(h) * w("attn_norm"), w("att_proj")).chunk(3, -1)
        ]
        f = torch.outer(
            torch.arange(x.size(1), device=device).float(),
            10000 ** (-torch.arange(16, device=device) / 16),
        ).repeat(1, 2)

        def rot(y):
            return y * f.cos() + torch.cat((-y[..., 16:], y[..., :16]), -1) * f.sin()

        head = F.scaled_dot_product_attention(rot(q), rot(k), v, is_causal=True)
        h = h + F.linear(head.transpose(1, 2).reshape_as(h), w("attn_out"))
        up, g = F.linear(h * rms(h) * w("ff_norm"), w("ff_proj")).chunk(2, -1)
        p = up * F.silu(g)
        h = h + F.linear(p, w("ff_out"))
        if i in (0, 1, 4, 5, 6):
            yield i, p


def collect(m, ids, choices=None):
    chunks = {i: [] for i in (0, 1, 4, 5, 6)}
    for batch in ids.split(8):
        for i, p in early(m, batch):
            if choices is None:
                chunks[i].append(p)
            elif choices[i]:
                chunks[i].append(p[:, :, choices[i]])
    return {i: torch.cat(a) for i, a in chunks.items() if a}


def discover(m, ids):
    feats, lut, n = features(ids)
    layers = collect(m, ids)
    sel = {}
    cohort = {}
    for lag in (0, 1):
        y = labels(ids, lut, lag)
        for i, x in layers.items():
            scores = vr(x.flatten(0, 1), y)
            for kind, start, end in [("exact", n, len(feats)), ("source", 0, n)]:
                if end == start:
                    continue
                key = kind + str(lag)
                a = scores[start:end]
                cohort[key + "_" + str(i)] = a.max(0).values
                value, idx = a.flatten().max(0)
                j, u = divmod(idx.item(), 1536)
                if key not in sel or value > sel[key][0]:
                    sel[key] = (value.item(), i, u, start + j)
        del y
    for i, x in layers.items():
        a = mi((x > 0).float().mean(0))
        v, j = a.max(0)
        if "position" not in sel or v > sel["position"][0]:
            sel["position"] = (v.item(), i, j.item(), 0)
    save("discovery", cohort)
    return feats, lut, sel


def tails(x, ids, units):
    # all inputs are [documents, positions, coordinates]
    def stats(x):
        z = x.flatten(0, 1).double()
        z = z - z.mean(0)
        v = z.square().mean(0)
        c = z.pow(4)
        return c.mean(0) / v.square() - 3, c.max(0).values / c.sum(0), c.argmax(0)

    k, share, idx = stats(x)
    z = x.flatten(0, 1).double()
    z[idx, torch.arange(x.size(-1), device=device)] = float("nan")
    z = z - z.nanmean(0)
    trim = z.pow(4).nanmean(0) / z.square().nanmean(0).square() - 3

    def side(a, distinct):
        if distinct:
            v, pos = a.max(1)
            d = v.topk(20, 0).indices
            ix = d * ids.size(1) + pos.gather(0, d)
        else:
            ix = a.flatten(0, 1).topk(20, 0).indices
        tokens = ids.flatten()[ix]
        concentration = (tokens[:, None] == tokens[None, :]).float().mean(1).amax(0)
        return concentration, ix, tokens

    r = {"k": k, "share": share, "trim": trim, "maximum": idx, "units": units}
    for unique in (0, 1):
        a, b, t = side(x, unique)
        c, d, u = side(-x, unique)
        r["c" + str(unique)] = torch.maximum(a, c)
        if not unique:
            r.update(top=b, bottom=d, top_ids=t, bottom_ids=u)
    return r


def endpoint(m, ids, step, frozen):
    feats, lut, sel = frozen
    choices = {i: [] for i in (0, 1, 4, 5, 6)}
    for _, i, u, j in sel.values():
        choices[i].append(u)
    choices[0] = list(range(1536))
    rng = np.random.default_rng(0)
    units = rng.choice(1536, 100, replace=False)
    directions = torch.tensor(
        rng.normal(size=(1536, 100)), dtype=torch.float32, device=device
    )
    directions /= directions.norm(dim=0)
    acts = collect(m, ids, choices)
    r = {}
    for key, (score, i, u, j) in sel.items():
        x = acts[i][:, :, choices[i].index(u)]
        r[key] = x
        if key == "position":
            r["mi"] = mi((x[256:] > 0).float().mean(0))
            r["mi_null"] = mi(
                (
                    x[256:].gather(
                        1, torch.rand(x[256:].shape, device=device).argsort(1)
                    )
                    > 0
                )
                .float()
                .mean(0)
            )
        else:
            b = lut[ids, j]
            if key.endswith("1"):
                b = b.roll(1, 1)
                b[:, 0] = False
            r[key + "_vr"] = vr(x[256:].reshape(-1, 1), b[256:].reshape(-1, 1))
    for label, chunk in [("disc", slice(None, 256)), ("eval", slice(256, None))]:
        for name, x in [
            ("units", acts[0][chunk][:, :, units]),
            ("random", acts[0][chunk] @ directions),
        ]:
            for k, v in tails(x, ids[chunk], units).items():
                r[label + "_" + name + "_" + k] = v
    save("lex" + str(step), r)
