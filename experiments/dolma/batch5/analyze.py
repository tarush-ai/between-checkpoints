from dynamics import *
from scipy.stats import spearmanr, rankdata, hypergeom


def lexical():
    for step in [29052, 29042]:
        out = {}
        for r in [0, 1]:
            a = np.load(f"lex{step}_{r}.npz")
            for i in [0, 4, 8, 12, 15]:
                K = a[f"k{i}"]
                S = np.stack([a[f"s{i}_{sign}"] for sign in [-1, 1]])
                res = {}
                for name, j, h in [("all", 0, 0), ("unique", 1, 0), ("trim", 2, 1)]:
                    k = K[h]
                    s = S[:, j, 0]
                    adjusted = s - S[:, j, 1]
                    v = adjusted.max(0)

                    def rho(t):
                        return [
                            spearmanr(k[q : q + 256], t[q : q + 256]).statistic
                            for q in [0, 256]
                        ]

                    draws = np.random.default_rng(591).integers(256, size=(5000, 256))

                    def boot(q):
                        x = rankdata(k[draws + q], axis=1)
                        y = rankdata(v[draws + q], axis=1)
                        x -= x.mean(1, keepdims=True)
                        y -= y.mean(1, keepdims=True)
                        return (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1))

                    b = boot(0)
                    c = boot(256)
                    res[name] = dict(
                        raw=rho(s.max(0)),
                        minus=rho(adjusted[0]),
                        plus=rho(adjusted[1]),
                        adjusted=rho(v),
                        bounds=np.quantile(
                            np.stack([b, b - c]), [0.0025, 0.9975], axis=1
                        ).T,
                    )
                out[f"{r}_{i}"] = res
        save(f"assoc{step}", out)


def endpoint():
    g = get("lock")
    a, b = [q["top"] for q in g["lock"]]
    dist = np.array([1.0])
    for i in range(16):
        x, y = [sum(k // 12 == i for k in z) for z in [a, b]]
        dist = np.convolve(dist, hypergeom.pmf(np.arange(min(x, y) + 1), 12, x, y))
    result = dict(
        overlap=len(set(a) & set(b)),
        tail=dist[len(set(a) & set(b)) :].sum(),
        expected=dist @ np.arange(len(dist)),
    )
    for st in [29052, 29042]:
        for r in [1, 2, 3]:
            if r == 3:
                g["sets"] = get("wide")["sets"]
            for j in range(2):
                z = get(f"e{st}_{r}_{j}")

                def cl(v):
                    return np.array(v).reshape(-1, 4).mean(1)

                row = dict(
                    competence=interval(
                        np.array(z["clean"]).reshape(-1, 2, 2).mean(1), 4
                    ),
                    cells=ci(np.array(z["clean"]).reshape(-1, 4)),
                    accuracy=ci(cl(np.array(z["clean"]) > 0)),
                    primary=interval(cl(z["clean"]) - cl(z["full"]), 2),
                )
                for group in ["shared", "io", "agr"]:
                    row[group] = interval(cl(z[group]), 4)
                own, other = ["io", "agr"] if j == 0 else ["agr", "io"]
                if g["sets"][own] and g["sets"][other]:
                    row["specific"] = interval(
                        (
                            cl(z[own]) / len(g["sets"][own])
                            - cl(z[other]) / len(g["sets"][other])
                        )
                        / cl(z["clean"]).mean(),
                        4,
                    )
                for k in sorted(set(g["lock"][j]["standing"] + g["lock"][j]["backup"])):
                    full, half, sham, rev = [
                        np.array([cl(v) for v in z[mode + str(k)]])
                        for mode in ["full", "half", "sham", "reverse"]
                    ]
                    row[k] = dict(
                        full=interval(full.T, 16),
                        half=interval(half.T, 16),
                        reverse=interval(rev.T, 16),
                        sham=interval(sham.T, 16),
                        controls=interval(
                            np.stack(
                                [
                                    full[4] - sham[4],
                                    full[2] - sham[2],
                                    full[2] - half[2],
                                    half[2] - 0.25 * full[2],
                                    0.75 * full[2] - half[2],
                                    full[3] - sham[3],
                                ],
                                1,
                            ),
                            16,
                        ),
                    )
                result[f"{st}_{r}_{j}"] = row
    save("effects", result)


def routes():
    for r in [0, 1]:
        out = {}
        prev = None
        trajectory = []
        for st in grid:
            a = np.load(f"r{r}_{st}.npz")
            x = a["gap"]
            top = a["top"].all(1)
            p = a["patch"]
            y = np.stack(
                [
                    x[:, 0],
                    x[:, 1],
                    x[:, [2, 4]].mean(1),
                    -x[:, [3, 5]].mean(1),
                    x[:, [6, 8]].mean(1),
                    -x[:, [7, 9]].mean(1),
                    x[:, 10] - x[:, 3],
                    x[:, 11] - x[:, 3],
                    top,
                    (x[:, [2, 4]].mean(1) - x[:, [3, 5]].mean(1)) / 2,
                    (x[:, [6, 8]].mean(1) - x[:, [7, 9]].mean(1)) / 2,
                    x[:, 2] - x[:, 0],
                    x[:, 2] - x[:, 5],
                ],
                1,
            )

            def pair(v):
                return v.reshape(20, 2, -1).mean(1)

            traj = pair(y)
            trajectory.append(traj)
            acc = a["acc"]
            cost = a["cost"]
            net = cost[0] - cost[1]
            out[st] = dict(
                route=ci(traj),
                patch=ci(pair(p)),
                recall=int(top.sum()),
                conflict_on_known=ci(
                    pair(np.column_stack([top * (x[:, 3] < 0), top * (x[:, 5] < 0)]))
                ),
                acc=ci(acc.transpose(3, 0, 2, 1)),
                net=ci(net.transpose(3, 1, 2, 0)),
                align=a["align"],
                peaks=acc.mean(-1).argmax(1),
            )
            if prev is not None:
                # every adjacent depth and time comparison, both features/readers
                out[st]["delta"] = interval(
                    (acc - prev[0]).transpose(3, 0, 2, 1), 25 * 16 * 4
                )
                out[st]["causalDelta"] = interval(
                    (net - prev[1]).transpose(3, 1, 2, 0), 25 * 16 * 4
                )
            prev = acc, net
        y = np.array(trajectory)
        contrasts = {}
        for i in range(1, 25):
            contrasts[grid[i]] = dict(
                rise=interval(y[i] - y[0], 325 * 13),
                fall=interval(y[i] - y[-1], 325 * 13),
            )
        save(f"routes{r}", out)
        save(f"transience{r}", contrasts)


def timing():
    a = get("slopes")
    res = {}
    for k in ["uniformfixed", "uniformlocal", "energyfixed", "energylocal"]:
        v = [q["metrics"][k] for q in a.values()]
        good = np.array(
            [
                [
                    x["agree"][i] == 1
                    and x["clip"][i] == 1
                    and x["finite"][i] == 1
                    and x["excess"][i][1] > 0
                    and x["unit"][i][1] > 0
                    for i in range(16)
                ]
                for x in v
            ]
        )
        res[k] = dict(
            onset=[
                next(
                    (
                        [grid[j - 1] if j else None, grid[j]]
                        for j in range(24)
                        if good[j:, i].all()
                    ),
                    None,
                )
                for i in range(16)
            ],
            passes=good,
        )
    save("timing", res)


if __name__ == "__main__":
    for fn in sys.argv[1:]:
        globals()[fn]()
