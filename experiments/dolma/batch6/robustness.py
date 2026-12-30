from analyze import *
from energy6 import directions


def control(r):
    rng = np.random.default_rng(675)
    sign = rng.choice([-1.0, 1.0], (256, 80))
    key = f"{r}_11"

    def readers(z):
        x = z["x" + key].reshape(2, 150, 2, 384).astype(float)
        dx = (x[:, :80, 1] - x[:, :80, 0]).mean(0)
        w = np.vstack([dx.mean(0), sign @ dx])
        return w / np.linalg.norm(w, axis=1, keepdims=True)

    frozen = readers(state(29052))
    rows = []
    for s in S:
        z = state(s)
        g = z["g" + key].reshape(2, 150, 2, 384)[:, 80:].astype(float)
        row = []
        for u in [readers(z), frozen]:
            energy = np.log2(((g @ u.T) ** 2).mean((0, 1, 2)))
            row.append(
                [
                    energy[0] - energy[1:].mean(),
                    (1 + (energy[1:] >= energy[0]).sum()) / 257,
                ]
            )
        rows.append(row)
    return np.array(rows)


def plateau(a, typed, wrong):
    out = []
    for j in range(3, len(S) - 2):
        band = a[j - 3 : j + 1].mean(1)
        if (
            typed[j - 3] >= 0.2
            and S[j] - S[j - 3] >= 3750
            and np.ptp(band) <= 0.05 + 1e-9
        ):
            hits = [
                k
                for k in range(j + 1, len(S) - 2)
                if min(a[k : k + 2].mean(1)) >= band.mean() + 0.1 - 1e-9
            ]
            out.append(
                dict(
                    start=S[j - 3],
                    end=S[j],
                    exact=band,
                    first=None if not hits else S[hits[0]],
                    change=None
                    if not hits
                    else ci(a[hits[0]] - a[j - 3 : j + 1].mean(0), 26 * 26),
                    wrong=None
                    if not hits
                    else ci(wrong[hits[0]] - wrong[j - 3 : j + 1].mean(0), 26 * 26),
                )
            )
    return out


def factual():
    data = [words(state(s))[2] for s in S]
    weak = ~data[2]["exact"][:, 0].any(-1)
    result = []
    for d in [1, 2]:
        x = np.array([q["exact"][:, d].mean(1) for q in data])
        v = np.array([q["typed"][:, d].mean() for q in data])
        w = np.array([q["conditional_wrong"][weak, d].mean(1) for q in data])
        result.append(plateau(x, v, w))
    from fact6 import panel4

    y = []
    for s in S:
        strings = [
            tok.decode(p.tolist(), skip_special_tokens=False).lstrip()
            for p in np.load(f"fourth{s}.npy")
        ]
        y.append(
            np.array(
                [
                    next(
                        (
                            q
                            for q in items["states"]
                            if re.match(re.escape(q) + r"\b", w)
                        ),
                        "",
                    )
                    for w in strings
                ]
            ).reshape(40, 2, 2)[:, :, 0]
        )
    y = np.array(y)
    v = y != ""
    x = y == np.array([p[0] for p in items["facts"]])[None, :, None]
    result.append(plateau(x.mean(2), v.mean((1, 2)), (v & ~x).mean(2)))
    save("plateaus", result)


def peakcheck():
    a = json.load(open("M065.json"))
    out = []
    for r in range(2):
        controls = control(r)
        e = a[f"{r}_11"]
        tr = e["trajectory"]
        peaks = e["search"]
        events = []
        for pair in peaks["refit"]["pairs"]:
            j, l, k = map(S.index, pair["steps"])
            if not all(S[i] in peaks["frozen"]["peaks"] for i in [j, k]):
                continue
            z = np.array([[q[m]["ce"] for m in ["refit", "frozen"]] for q in tr])
            events.append(
                dict(
                    steps=pair["steps"],
                    height=np.minimum(z[j], z[k]) - z[l],
                    paired=np.minimum(controls[j, :, 0], controls[k, :, 0])
                    - controls[l, :, 0],
                    cost=[tr[i]["excess"] for i in [j, l, k]],
                    minimum_random=min(
                        tr[i][m]["random"] for i in [j, k] for m in ["refit", "frozen"]
                    ),
                )
            )
        out.append(dict(steps=S, controls=controls, events=events))
    save("peak_checks", out)


if __name__ == "__main__":
    factual()
    peakcheck()
