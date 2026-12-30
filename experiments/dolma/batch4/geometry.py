from base import *
from collections import Counter

freq = Counter(np.load(cache / "panel.npy").flatten().tolist())
pool = {
    l: [
        i
        for i, s in enumerate(vocab)
        if len(s) == l
        and s.startswith(" ")
        and s[1:].isascii()
        and s[1:].islower()
        and s[1:].isalpha()
        and freq[i] > 0
        and enc(s) == [i]
    ]
    for l in range(3, 12)
}
print(list(map(len, pool.values())), flush=True)


def make(split, n, seed):
    rng = np.random.default_rng(seed)

    def line(length, k):
        sizes = np.full(k, 3)
        for _ in range(length - 3 * k):
            sizes[rng.choice(np.where(sizes < 11)[0])] += 1
        return [int(rng.choice(pool[l][split::4])) for l in sizes]

    data = []
    meta = []
    for a in range(n):
        k = 5 + a % 3
        w = 32 + 2 * (a % 5) + split % 2
        c = 28 + 2 * ((a // 5) % 5) + split % 2
        prefix = [token("Text")] * (1 + a % 4) + [187]
        for wid in (w, w + 8):
            context = prefix + sum([line(wid, 6) + [187] for _ in range(4)], [])
            for count in (c, c + 8):
                l = line(count - 3, k - 1) + [token("of")]
                data.append(context + l)
                meta.append(
                    [
                        count,
                        wid,
                        k,
                        len(context + l),
                        np.mean([np.log1p(freq[i]) for i in l]),
                        np.mean(l),
                    ]
                )
    X = torch.tensor([s + [1] * (max(map(len, data)) - len(s)) for s in data])
    return X, np.array(meta)


def collect(m, panel):
    X, meta = panel
    out = []
    native = []
    for x, t in zip(X.split(48), torch.tensor(meta[:, 3], dtype=torch.long).split(48)):
        a = []
        y = m(x, lambda i, o, y, *rest: a.append(y[torch.arange(len(x)), t - 1]))[
            torch.arange(len(x)), t - 1
        ]
        out.append(torch.stack(a, 1))
        native.append(logodds(m, y))
    return torch.cat(out).numpy().astype(float), torch.cat(native).numpy()


def logodds(m, y):
    z = m.logits(y)
    l = z[:, 187].clone()
    z[:, 187] = -torch.inf
    return l - z.logsumexp(1)


def fit(X, M):
    Y = M[:, 0]
    mu = X.mean(0)
    U = np.linalg.eigh(np.cov(X.T))[1][:, -6:]

    def features(X, M):
        a = (X - mu) @ U
        return [
            M[:, 2:],
            X - mu,
            a,
            np.column_stack(
                [a] + [a[:, i] * a[:, j] for i in range(6) for j in range(i + 1)]
            ),
        ]

    rules = []
    for a in features(X, M):
        avg = a.mean(0)
        sd = a.std(0) + 1e-8
        b = (a - avg) / sd
        rules.append(
            (
                avg,
                sd,
                np.linalg.solve(b.T @ b + np.eye(b.shape[1]) * 5, b.T @ (Y - Y.mean())),
            )
        )

    def predict(X, M):
        return np.stack(
            [
                (a - avg) / sd @ w + Y.mean()
                for a, (avg, sd, w) in zip(features(X, M), rules)
            ],
            1,
        )

    return predict, U


def contrasts(a):
    b = a.reshape(-1, 2, 2, *a.shape[1:])
    return np.stack([(b[:, :, 1] - b[:, :, 0]).mean(1), (b[:, 1] - b[:, 0]).mean(1)], 1)


def axes(X, U):
    d = contrasts(X).mean(0)
    a = d[0] @ U @ U.T
    b = d[1] - a * (a @ d[1]) / (a @ a)
    return np.stack([a, b])


def edit(m, panel, i, d):
    X, M = panel
    out = []
    for x, t in zip(X.split(64), torch.tensor(M[:, 3], dtype=torch.long).split(64)):
        r = torch.arange(len(x))

        def hook(j, o, y, *rest):
            if j == i:
                y[r, t - 1] += torch.as_tensor(d[: len(x)], dtype=y.dtype)

        out.append(logodds(m, m(x, hook)[r, t - 1]))
    return torch.cat(out).numpy()


if __name__ == "__main__":
    train = make(0, 150, 451)
    val = make(2, 50, 452)
    test = make(1, 100, 453)
    for step in [29052, 29042]:
        m = Decoder(step)
        if step == 29052:
            X, _ = collect(m, train)
            V, L = collect(m, val)
            scan = []
            models = []
            for i in range(16):
                predict, U = fit(X[:, i], train[1])
                d = axes(X[:, i], U)
                models.append((predict, d))
                err = np.abs(predict(V[:, i], val[1]) - val[1][:, :1]).mean(0)
                cost = [
                    (edit(m, val, i, np.tile(a, (len(V), 1))) - L).mean() for a in d
                ]
                scan.append([*err, *cost])
            g = int(np.argmin([r[3] - min(r[:3]) for r in scan]))
            h = int(np.argmax([min(r[4], -r[5]) for r in scan]))
            write(
                "geometry_lock",
                dict(scan=scan, count=g, line=h, axes=[models[j][1] for j in (g, h)]),
            )
            print(g, h, scan[g], scan[h], flush=True)
        T, L = collect(m, test)
        out = {}
        for j in set([g, h]):
            pred, d = models[j]
            y = pred(T[:, j], test[1])
            e = np.abs(y - test[1][:, :1]).reshape(-1, 4, 4).mean(1)
            result = dict(
                error=ci(e), excess=ci(e[:, :3] - e[:, 3:]), native=ci(contrasts(L))
            )
            rng = np.random.default_rng(495)
            for k, a in enumerate(d):
                delta = edit(m, test, j, np.tile(a, (len(T), 1))) - L
                noise = rng.normal(size=T[:, j].shape)
                noise *= np.linalg.norm(a) / np.linalg.norm(
                    noise, axis=1, keepdims=True
                )
                rand = edit(m, test, j, noise) - L
                shift = pred(T[:, j] + a, test[1])[:, 3] - y[:, 3]
                result[k] = ci(
                    np.column_stack([delta, rand, delta - rand, shift])
                    .reshape(-1, 4, 4)
                    .mean(1)
                )
            out[j] = result
        write("geometry" + str(step), out)
