from dev import *
import itertools


def onset(flags):
    for j in range(len(flags) - 1):
        if flags[j] and flags[j + 1]:
            return [grid[j - 1] if j else None, grid[j]]


def analyse():
    A = [read("state" + str(i)) for i in grid]
    B = [np.load(D / f"state{i}.npz") for i in grid]
    ag = [a["agree"] for a in A]
    top = sorted(set([151, 186] + [a["order"][0] for a in ag]))
    write("candidates", top)
    costs = []
    for i, a in zip(grid, ag):
        from cross import fill

        fill(i, top)
        costs.append(read("cross" + str(i)))
    native = np.stack([b["native"] for b in B])
    flags = []
    lossflags = []
    competent = []
    accs = []
    curves = []
    rates = []
    out = {}
    boot = np.random.default_rng(490).multinomial(128, np.ones(128) / 128, size=2000)
    for i, (a, b, u, c) in enumerate(zip(A, B, ag, costs)):
        ind = a["ind"]
        copy = [
            h
            for h, e in ind["heads"].items()
            if min(e[0][1], e[1][1], e[3][1], ind["base"][1]) > 0
        ]
        flags.append(bool(copy))
        loss = ci((b["loss"] - B[0]["loss"]).mean(1))
        lossflags.append(loss[1] > 0 and a["loss"][1] > 0)
        W = np.vstack([native, b["refit"], B[-1]["refit"], b["shuffle"]])
        W /= np.linalg.norm(W, axis=1, keepdims=True)
        sign = np.tile([1, -1], 512)

        def accuracy(s):
            return (s * sign[:, None] > 0).reshape(128, 8, -1).mean(1)

        y = b["test"] @ W.T
        acc = accuracy(y)
        centered = accuracy(y - (b["train"] @ W.T).mean(0))
        np.testing.assert_array_equal(
            (np.array(u["base"]) > 0).reshape(128, 8).mean(1), acc[:, i]
        )
        ix = [i, -3, -2, -1, -4]
        rates.append(acc[:, ix])
        accs.append(acc[:, i])
        margin = np.array(u["base"]).reshape(128, 4, 2).mean(1)
        competent.append(bool(acc[:, i].mean() >= 0.8 and margin.mean(0).min() > 0))
        v = np.array(u["curves"])
        den = np.array(u["den"])
        error = v.mean(2) / den.mean()
        assert np.max(error[:, -1]) < 0.001
        curve = np.take(
            sizes, ((boot @ v[0].T) / (boot @ den)[:, None] <= 0.2).argmax(1)
        )
        curves.append(curve)
        out[grid[i]] = dict(
            copy=copy,
            loss=loss,
            lossRaw=a["loss"],
            point=a["point"],
            competent=competent[-1],
            margins=ci(margin),
            accuracy=ci(acc[:, ix]),
            centered=ci(centered[:, ix]),
            exchange=ci(acc),
            readerAboveShuffle=ci(acc[:, [-3, -2]] - acc[:, [-1]]),
            rowGain=ci(acc[:, -4] - acc[:, i]),
            size=[sizes[np.argmax(e <= 0.2)] for e in error],
            error=error,
            sizeCI=np.quantile(curve, [0.025, 0.975]),
            costs={h: ci(vals) for h, vals in c.items()},
        )
    write("development", out)
    table = {}
    for i, j in itertools.combinations(np.flatnonzero(competent), 2):
        delta = ci(accs[j] - accs[i])
        if delta[1] <= -0.05 or delta[2] >= 0.05:
            continue
        hs = set([151, 186, ag[i]["order"][0], ag[j]["order"][0]])
        dif = {
            str(h): ci(np.array(costs[j][str(h)]) - costs[i][str(h)], 0.05 / (325 * 4))
            for h in hs
        }
        fall = [h for h, d in dif.items() if d[2] < 0]
        rise = [h for h, d in dif.items() if d[1] > 0]
        table[f"{grid[i]}-{grid[j]}"] = dict(
            accuracy=delta,
            cost=dif,
            fall=fall,
            rise=rise,
            shrink=np.quantile(curves[i] - curves[j], [0.025, 0.5, 0.975]),
        )
    write("comparisons", table)
    R = np.array(rates)
    events = dict(
        copy=onset(flags),
        loss=onset(lossflags),
        firstCompetent=onset(competent),
        handover=[k for k, r in table.items() if r["fall"] and r["rise"]],
    )
    for t in [0.7, 0.8, 0.9]:
        events[t] = [
            onset(
                [
                    bool(
                        a.mean() >= t
                        and ci(a)[1] > 0.5
                        and (k not in [1, 2] or ci(a - r[:, 3])[1] > 0)
                    )
                    for r, a in zip(R, R[:, :, k])
                ]
            )
            for k in [0, 1, 2, 4]
        ]
    write("events", events)
    print(events, flush=True)


def feature_analysis(f):
    raw = [np.load(D / f"features{f}_{s}.npz") for s in grid]
    acc = np.stack([a["acc"] for a in raw])
    null = np.stack([a["shuffle"] for a in raw])
    align = np.stack([a["identity"] == np.arange(36) for a in raw])

    def lower(x):
        return x.mean(2) - student.ppf(1 - 0.025 / (36 * 26 * 2), 79) * x.std(
            2, ddof=1
        ) / np.sqrt(80)

    flag = (acc.mean(2) >= 0.75) & (lower(acc) > 0.5) & (lower(acc - null) > 0) & align
    events = [onset(a) for a in flag.T]
    peak = np.stack([a["signal"] for a in raw]).argmax(0)
    valid = [j for j, e in enumerate(events) if e and e[0] != None]
    times = np.array([grid.index(events[j][1]) for j in valid])
    rng = np.random.default_rng(482)
    delays = []
    for j in range(2, 36, 3):
        match = [
            k
            for k in (j - 1, j - 2)
            if k in valid
            and abs(acc[:, j].mean(1).max() - acc[:, k].mean(1).max()) <= 0.05
        ]
        if match and j in valid:
            delays.append(grid.index(events[j][1]) - grid.index(events[match[0]][1]))

    def count(t):
        return int(np.bincount(t.astype(int)).max())

    cluster = (
        (
            1
            + sum(
                count((times + rng.integers(26, size=len(times))) % 26) >= count(times)
                for _ in range(5000)
            )
        )
        / 5001
        if len(times) > 1
        else None
    )
    delay = (
        (1 + np.sum((rng.choice([-1, 1], (5000, len(delays))) @ delays) >= sum(delays)))
        / 5001
        if delays
        else None
    )
    write(
        "alignment" + str(f),
        dict(
            events=events,
            peak=peak,
            valid=valid,
            cluster=cluster,
            delays=delays,
            delayP=delay,
            acc=acc.mean(2),
            null=null.mean(2),
            align=align,
            lower=lower(acc),
        ),
    )


if __name__ == "__main__":
    analyse()
    for f in [0, 1]:
        feature_analysis(f)
