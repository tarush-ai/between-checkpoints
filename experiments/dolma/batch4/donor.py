from geometry import *


# reserve fourth vocabulary partition. Cross all count, width and token factors.
def panel():
    rng = np.random.default_rng(4507)

    def line(n, k):
        a = np.full(k, 3)
        for _ in range(n - 3 * k):
            a[rng.choice(np.flatnonzero(a < 11))] += 1
        return [rng.choice(pool[l][3::4]) for l in a]

    data = []
    meta = []
    for trial in range(120):
        k = 6 + trial % 3
        w = [31, 35, 39, 43][trial // 3 % 4]
        c = [27, 31, 35, 39, 43][trial // 12 % 5]
        prefix = [token("Text")] * (1 + trial // 60) + [187]
        currents = [line(n - 3, k - 1) + [token("of")] for n in [c, c + 8]]
        for wid in [w, w + 8]:
            ctx = prefix + sum([line(wid, 6) + [187] for _ in range(5)], [])
            for n, l in zip([c, c + 8], currents):
                data.append(ctx + l)
                meta.append(
                    [
                        n,
                        wid,
                        k,
                        len(ctx + l),
                        np.mean([np.log1p(freq[i]) for i in l]),
                        np.mean(l),
                    ]
                )
    assert all(enc(tok.decode(list(map(int, row)))) == row for row in data)
    return torch.tensor(
        [row + [1] * (max(map(len, data)) - len(row)) for row in data]
    ), np.array(meta)


if __name__ == "__main__":
    test = panel()
    lock = read("geometry_lock")
    h = lock["line"]
    U = np.array(lock["axes"][1])
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    train = make(0, 150, 451)
    for step in [29052, 29042]:
        m = Decoder(step)
        if step == 29052:
            X, _ = collect(m, train)
            rules = [fit(X[:, j], train[1])[0] for j in range(16)]
        V, L = collect(m, test)
        out = dict(native=ci(contrasts(L)), decoders={})
        for j, pred in enumerate(rules):
            e = (
                np.abs(pred(V[:, j], test[1]) - test[1][:, :1])
                .reshape(-1, 4, 4)
                .mean(1)
            )
            out["decoders"][j] = dict(
                mae=ci(e), gain=ci(e[:, :3] - e[:, 3:], 0.05 / 16)
            )
        rng = np.random.default_rng(4522)
        for k, u in enumerate(U):
            index = np.arange(len(V))
            donor = index ^ (k + 1)
            d = ((V[donor, h] - V[:, h]) @ u)[:, None] * u
            sham = ((V[index ^ (2 - k), h] - V[:, h]) @ u)[:, None] * u
            rnd = rng.normal(size=d.shape)
            rnd *= np.linalg.norm(d, axis=1, keepdims=True) / np.linalg.norm(
                rnd, axis=1, keepdims=True
            )
            sign = np.sign(test[1][donor, k] - test[1][:, k]) * (-1) ** k
            a, b, c = [
                ((edit(m, test, h, v) - L) * sign).reshape(-1, 4).mean(1)
                for v in [d, sham, rnd]
            ]
            out[k] = ci(np.stack([a, b, c, a - b, a - c], 1))
            print(step, k, out[k], flush=True)
        write("donor" + str(step), out)
