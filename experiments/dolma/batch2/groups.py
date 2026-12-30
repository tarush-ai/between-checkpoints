from base import *

sys.path.insert(0, str(D / "inputs/lib"))
import igraph as ig, leidenalg as la
from scipy.sparse import csr_matrix
from extensions import attributed


def data(start, n):
    x = fresh()[start : start + n, :16].clone()
    # Add varied conventional completion contexts to the natural background.
    tails = [
        " United States of",
        " http://www",
        " in order",
        " New York",
        " at the end of the",
        " as well",
        " on the other",
        " for example,",
        " in the United",
        " one of the most",
        " all rights",
        " first of",
        " thank you very",
        " for more information",
        " the University of",
        " according to the",
    ]
    for j, b in enumerate(x):
        if j % 2:
            ids = enc(tails[(j // 2) % len(tails)])
            b[-len(ids) :] = torch.tensor(ids)
    return x


def attrib(m, x):
    with torch.enable_grad():
        a = torch.cat([attributed(m, b) for b in x.split(32)])
    return (a + torch.arange(14)[None, :, None] * 1536).flatten(1).numpy()


def graph(a):
    n = len(a)
    f = np.bincount(a.flatten(), minlength=21504)
    X = csr_matrix(
        (np.ones(a.size, dtype=np.float32), (np.repeat(np.arange(n), 70), a.flatten())),
        shape=(n, len(f)),
    )
    g = (X.T @ X).tocoo()
    ok = (g.row < g.col) & (g.data >= 5)
    i, j = g.row[ok], g.col[ok]
    mu = f[i] * f[j] / n
    z = (g.data[ok] - mu) / np.sqrt(mu * (1 - f[i] / n) * (1 - f[j] / n) * n / (n - 1))
    ok = z >= 8
    G = ig.Graph(n=len(f), edges=list(zip(i[ok].tolist(), j[ok].tolist())))
    G.es["weight"] = z[ok].tolist()
    found = set()
    for gamma in [32, 64, 128, 256, 512, 1024, 8, 12, 16, 24]:
        part = la.find_partition(
            G,
            la.CPMVertexPartition,
            weights="weight",
            resolution_parameter=gamma,
            seed=73,
        )
        for c in part:
            v = tuple(sorted(k for k in c if f[k] <= n * 0.2))
            if 2 <= len(v) <= 128:
                found.add(v)
    print("graph", n, G.ecount(), len(found), flush=True)
    return sorted(found), np.where(f > n * 0.2)[0].tolist(), f


def evals(m, x, group, hubs, extra=False):
    layers = sorted({u // 1536 for u in group})

    def run(keep=None, remove=()):
        def hook(i, old, y, p, A, q, k, h, v):
            if i not in layers:
                return
            mask = torch.full((1536,), keep is None, dtype=torch.bool)
            if keep is not None:
                mask[[u % 1536 for u in list(keep) + hubs if u // 1536 == i]] = True
            mask[[u % 1536 for u in remove if u // 1536 == i]] = False
            y[:, -1] = h[:, -1] + F.linear(p[:, -1] * mask, m.layer(i, "ff_out"))

        return m.logits(
            m(x, hook if keep is not None or remove else None)[:, -1]
        ).log_softmax(1)

    lp = run()

    def kl(*args):
        return (lp.exp() * (lp - run(*args))).sum(1)

    z = torch.stack([kl(None, group), kl(group), kl([])], 1)
    if extra:
        return z, kl
    return z


def passes(z):
    return (z[:, 0] >= 0.7) & (z[:, 1] <= 0.2) & (z[:, 2] >= 0.7)


def spans(c):
    layers = sorted(set(k // 1536 for k in c))
    for i, l in enumerate(layers):
        for h in layers[i:]:
            s = tuple(k for k in c if l <= k // 1536 <= h)
            if len(s) >= 2:
                yield s


if __name__ == "__main__":
    m = Decoder(29052)
    x = data(0, 1536)
    a = attrib(m, x)
    np.save("attr.npy", a)
    groups, hubs, f = graph(a)
    candidates = {}
    for c in groups:
        for s in spans(c):
            if s in candidates:
                continue
            cnt = np.isin(a, s).sum(1)
            ix = np.where(cnt >= max(2, len(s) * 0.4))[0]
            if len(ix) >= 7:
                candidates[s] = ix
    print("spans", len(candidates), flush=True)
    # Prioritize frequent coactivation and larger subsets covering several layers.
    order = sorted(
        candidates, key=lambda c: -(len(c) ** 0.75) * len(candidates[c]) ** 0.5
    )
    write("graph", dict(groups=groups, hubs=hubs, order=order))
    trials = []
    for i, c in enumerate(order[:80]):
        ix = candidates[c][:16]
        z = evals(m, x[ix], c, hubs)
        n = int(passes(z).sum())
        trials.append([n, c, z.mean(0).tolist(), len(ix)])
        if n or i % 10 == 0:
            print(i, trials[-1], flush=True)
        if i % 10 == 9:
            write("group_search", trials)
    write("group_search", trials)
