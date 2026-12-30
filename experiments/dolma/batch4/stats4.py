from compare import *


def repair():
    L = np.array([np.load(D / f"loss{i}.npy") for i in grid])
    rows = {}
    flags = []
    for s, a in zip(grid, L):
        d = ci(a - L[0])
        raw = ci(a)
        flags.append(min(v[1] for v in d[:2] + raw[:2]) > 0)
        rows[s] = dict(raw=raw, change=d)
    write("context", dict(window=onset(flags), states=rows))


def extra():
    a = read("development")
    rows = {}
    for s in grid:
        u = read("state" + str(s))["agree"]
        err = np.array(u["curves"])[0].mean(1) / np.mean(u["den"])
        margins = np.array(u["base"]).reshape(128, 2, 2, 2)
        costs = read("cross" + str(s))
        rows[s] = dict(
            accuracy=ci((margins > 0).mean((2, 3))),
            sizes=[sizes[np.argmax(err <= v)] for v in [0.1, 0.15, 0.2, 0.25, 0.3]],
            relative={h: np.mean(q) / np.mean(u["den"]) for h, q in costs.items()},
        )
    write("sensitivity", rows)


if __name__ == "__main__":
    repair()
    extra()
