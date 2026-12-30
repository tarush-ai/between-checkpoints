from decoder import *
from tokenizers import Tokenizer
import time, re

torch.set_grad_enabled(False)
torch.backends.cudnn.allow_tf32 = False
tok = Tokenizer.from_file(str(cache / steps[29052]["revision"] / "tokenizer.json"))


def enc(t):
    return tok.encode(t, add_special_tokens=False).ids


def arr(t):
    return t.detach().cpu().numpy()


def T(x):
    return torch.as_tensor(x, device=device)


items = json.load(open("items.json"))
frames = items["frames"]


def pad(rows):
    n = T([len(x) for x in rows])
    return T([x + [0] * (int(max(map(len, rows))) - len(x)) for x in rows]), n - 1


def end(x, j):
    return x[torch.arange(len(j), device=device), j]


def unit(x):
    return F.normalize(x, dim=-1)


def language():
    rows = []
    for j, p in enumerate(items["translation"]):
        r = int(j >= 45)
        for d in range(2):
            a, b = p[d], p[1 - d]
            lo, hi = (0, 13) if j < 13 else ((13, 45) if not r else (45, 77))
            foil = items["translation"][lo + (j - lo + 1) % (hi - lo)][1 - d]
            for f in [2 * r + d, 16]:
                rows.append([62, j, d, f, frames[f].format(a), [b, a, foil]])
    for j, (a, b, c, u, v, *_) in enumerate(items["verbs"]):
        r = int(j >= 28)
        for d, (w, answers) in enumerate([(a, [b, c, a]), (u, [v, u, b])]):
            for f in [4 + 2 * r, 5 + 2 * r, 17 + r]:
                rows.append([63, j, d, f, frames[f].format(w), answers])
    for j, (s, *cs) in enumerate(items["facts"]):
        for d, c in enumerate(cs):
            for f in [8, 9] if d < 2 else [10, 11]:
                rows.append([64, j, d, f, frames[f].format(c), [s]])
    return rows


def score(m, rows, small=False):
    # One causal pass per distinct candidate prefix. Include each token once.
    queries = []
    ix = []
    base = []
    for i, (_, j, d, f, p, answers) in enumerate(rows):
        a = enc(p)
        base.append(a)
        for k, b in enumerate(answers):
            y = enc(" " + b)
            assert a + y == enc(p + " " + b)
            for l, t in enumerate(y):
                queries.append(tuple(a + y[:l]))
                ix.append((i, k, t))
    unique = list(dict.fromkeys(queries))
    index = {x: i for i, x in enumerate(unique)}
    pos = T([index[x] for x in queries])
    idx = T(ix)
    states = T([enc(" " + s)[0] for s, *_ in items["facts"]])
    out = {}
    for block in [None, 7, 12]:
        hidden = []
        for h in range(0, len(unique), 192):
            ids, j = pad([list(x) for x in unique[h : h + 192]])
            hidden.append(end(m(ids, bypass=block), j))
        h = torch.cat(hidden)
        values = torch.zeros(len(ix), device=device)
        tops = []
        mass = []
        for l in range(0, len(h), 256):
            z = m.logits(h[l : l + 256]).log_softmax(-1)
            mask = (pos >= l) & (pos < l + len(z))
            values[mask] = z[pos[mask] - l, idx[mask, 2]]
            tops.append(z.argmax(-1))
            mass.append(z[:, states])
        table = np.zeros((len(rows), 3))
        np.add.at(table, tuple(arr(idx[:, :2]).T), arr(values))
        out["lp" + str(block)] = table
        if block is None:
            keep = T([index[tuple(x)] for x in base])
            out["state_lp"] = arr(torch.cat(mass)[keep])
            out["top"] = arr(torch.cat(tops)[keep])
    subset = [x for x, r in zip(base, rows) if r[0] == 62]
    gen = []
    for l in range(6):
        ids, j = pad(subset)
        y = arr(m.logits(end(m(ids), j)).argmax(-1)).tolist()
        gen.append(y)
        for a, b in zip(subset, y):
            a.append(b)
    out["greedy"] = np.array(gen).T
    return out


def concept(m, r, small=False):
    nouns = (
        items["nouns"][:10]
        if small
        else items["nouns"][:150]
        if r == 0
        else items["nouns"][:80] + items["nouns"][150:]
    )
    rows = [
        enc(frames[12 + 2 * r + f].format(w + "s" * d))
        for f in range(2)
        for w in nouns
        for d in range(2)
    ]
    ids, j = pad(rows)
    Y = T([enc(" " + w)[0] for w in (["is", "are"] if not r else ["was", "were"])])
    assert len(set(Y.tolist())) == 2
    layers = [3, 7, 11]
    obs = {}

    def tap(i, o, x, *a):
        if i in layers:
            obs[i] = x

    with torch.enable_grad():
        h = m(ids, tap, hidden=m.w["wte.weight"][ids].detach().requires_grad_())
        z = m.logits(end(h, j))
        g = torch.autograd.grad(
            F.cross_entropy(z, Y.repeat(len(rows) // 2), reduction="sum"),
            list(obs.values()),
        )
        clean = z[:, Y].detach()
    out = {}
    for b, grad in zip(layers, g):
        x = obs[b].detach()
        v = end(x, j)
        u = unit(
            (
                v.reshape(2, len(nouns), 2, -1)[:, :80, 1]
                - v.reshape(2, len(nouns), 2, -1)[:, :80, 0]
            ).mean((0, 1))
        )
        delta = ((v.reshape(-1, 2, 384).flip(1).reshape_as(v) - v) @ u)[:, None]
        effects = [clean]
        for direction in [u, unit(torch.randn_like(v))]:
            patch = x.clone()
            patch[torch.arange(len(j), device=device), j] += delta * direction
            effects.append(m.logits(end(m(ids, start=b + 1, hidden=patch), j))[:, Y])
        out.update(
            {
                f"x{r}_{b}": arr(v),
                f"g{r}_{b}": arr(end(grad, j)),
                f"e{r}_{b}": arr(torch.stack(effects)),
            }
        )
    return out
