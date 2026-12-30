from analyze import *


def product():
    out = {}
    for st in [29052, 29042]:
        for t in range(2):
            for label in ["backup", "standing"]:
                a = get(f"products{st}_{t}")[label]

                def reduce(x):
                    return np.array(x).reshape(-1, 4).mean(1)

                b = np.array(a["full"])
                c = np.array(a["sham"])
                terms = dict(
                    clean=a["clean"],
                    alone=a["alone"],
                    write=a["write"],
                    hurt=b[0],
                    both=b[1],
                    damagedWrite=b[2],
                    increase=b[3],
                    necessity=b[4],
                    interaction=b[5],
                    clamp=b[6],
                    scale=b[7],
                    control=b[6] - c[6],
                    writeControl=b[3] - c[3],
                    half=a["half"][3],
                    reverse=a["reverse"][3],
                )
                out[f"{st}_{t}_{label}"] = {
                    k: interval(reduce(v), 8) for k, v in terms.items()
                }
    save("product_stats", out)


def extra():
    out = {}
    for st in [29052, 29042]:
        a = np.load(f"long{st}.npz")
        for i in [0, 4, 8, 12, 15]:
            k = a[f"k{i}"][1]
            z = np.stack([a[f"s{i}_{j}"][2] for j in [-1, 1]])
            null = np.stack([a[f"null{i}_{j}"][2] for j in [-1, 1]])

            def assoc(y):
                return [
                    spearmanr(k[q : q + 256], y[q : q + 256]).statistic
                    for q in [0, 256]
                ]

            out[f"{st}_{i}"] = dict(
                raw=assoc(z[:, 0].max(0)),
                freq=assoc((z[:, 0] - z[:, 1]).max(0)),
                position=assoc((z[:, 0] - null).max(0)),
            )
    save("extended", out)


def events():
    out = {}
    for r in range(2):
        a = get(f"routes{r}")
        for j, name in [(0, "subject"), (1, "distractor")]:
            row = []
            prev = None
            for st in grid:
                x = a[str(st)]
                peak = np.array(x["peaks"])[:, j]
                if prev is not None and (peak != prev).any():
                    row.append([last5, st, prev, peak])
                last5 = st
                prev = peak
            out[f"{name}{r}"] = row
    for panel in ["us", "capital"]:
        a = get(panel)
        keys = (
            ["novel", "context", "known", "conflict"]
            if panel == "us"
            else ["novel", "ctx", "known", "conflict"]
        )
        for k in keys:
            vals = [
                a[str(s)][k]["mean"][0] if panel == "us" else a[str(s)][k][0][0]
                for s in grid
            ]
            out[panel + k] = dict(
                peak=grid[np.argmax(vals)],
                crossings=[
                    [s, t]
                    for s, t, x, y in zip(grid, grid[1:], vals, vals[1:])
                    if (x > 0) != (y > 0)
                ],
            )
    save("events", out)


if __name__ == "__main__":
    product()
    extra()
    if Path("routes1.json").exists():
        events()
