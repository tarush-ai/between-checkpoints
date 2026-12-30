from dynamics import *


def summarize(a):
    y = a["base"]
    known = a["top"].all(1)

    def paired(x):
        return x.reshape(-1, 2).mean(1)

    def score(v, i):
        return (v[:, i] + v[:, i + 2] - v[:, i + 1] - v[:, i + 3]) / 4

    def conflict(v):
        return v[:, [3, 5]].mean(1)

    z = dict(
        stored=y[:, :2].mean(1),
        known=known.astype(float),
        correct=y[:, [2, 4]].mean(1),
        conflict=-conflict(y),
        novel=score(y, 6),
        context=score(y, 2),
        copy=score(y, 10),
        specific=score(y, 2) - score(y, 10),
        ctxLoss=score(a["sham"], 2) - score(a["no_context"], 2),
        ctxNovel=score(a["sham"], 6) - score(a["no_context"], 6),
        supply=y[:, [2, 4]].mean(1) - y[:, 0],
        knownConflict=known * (-conflict(y) > 0),
    )
    for i in ["7", "12"]:
        z["storeLoss" + i] = (a["unrelated" + i] - a["store" + i])[:, :2].mean(1)
        z["storeConflict" + i] = conflict(a["unrelated" + i]) - conflict(a["store" + i])
        z["storeNovel" + i] = score(a["unrelated" + i], 6) - score(a["store" + i], 6)
        for k in ["select", "compute"]:
            z[k + i] = conflict(a[k + i]) - conflict(a["wrong" + i])
    return {k: paired(v) for k, v in z.items()}


if __name__ == "__main__":
    out = {}
    rows = [summarize(np.load(f"us{st}.npz")) for st in grid]
    for i, s in enumerate(grid):
        out[s] = {
            k: dict(
                mean=ci(x),
                sim=interval(x, 26 * len(rows[0])),
                rise=interval(x - rows[0][k], 325 * len(rows[0])),
                fall=interval(x - rows[-1][k], 325 * len(rows[0])),
            )
            for k, x in rows[i].items()
        }
    save("us", out)
