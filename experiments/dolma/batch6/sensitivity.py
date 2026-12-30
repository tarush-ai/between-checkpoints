from map6 import *
from energy6 import directions
from scipy.stats import beta


def geom(z):
    return (
        np.array(
            [
                [[z[f"pr{i}_{d}_{rr}"] for i in range(16)] for d in range(2)]
                for rr in range(2)
            ]
        )
        .transpose(3, 0, 1, 2, 4)
        .reshape(16, 2, 2, 192)
    )


def sensitivity():
    base = geom(state(0))
    early = geom(state(1250))
    groups = matching(maps(state(29052)))
    out = []
    matrix = []
    for s in S:
        z = state(s)
        pr = geom(z)
        a = maps(z)[1].ravel()
        row = dict(step=s, fixed=[])
        path = np.stack(
            [
                np.concatenate([z[f"path{i}_{l}"] for l in range(64, 576, 64)], -1)
                for i in range(1, 16)
            ],
            1,
        ).reshape(3, -1, 512)
        for sign, g in zip([1, -1], groups):
            j, k = g[:, :2].astype(int).T
            ok = g[:, 2] <= 0.10
            p = path[:, j[ok]].mean(1)
            q = path[:, k[ok]].mean(1)
            row["fixed"].append(
                dict(
                    n=len(j),
                    kept=int(ok.sum()),
                    active=int((a[j] * sign >= 2).sum()),
                    neutral_active=int((a[k] * sign >= 2).sum()),
                    raw=p.mean(1),
                    control=q.mean(1),
                    relative=ci((p / q - 1).T, 156),
                )
            )
        matrix.append(row)
        if s not in [29042, 29052]:
            continue
        delta = (pr - base) * np.array([1, -1])[None, None, :, None]
        heads = np.flatnonzero((delta[:8].mean(0) >= 1).all((0, 1)))
        lo = np.array(ci(delta[8:], 768))[..., 1]
        tv = (
            np.array([[z[f"tv{i}_{d}"] for i in range(16)] for d in range(2)])
            .transpose(3, 2, 0, 1, 4)
            .reshape(576, 2, 2, 192)[320:]
        )
        out.append(
            dict(
                step=s,
                from1250=ci((pr[8:] - early[8:]).mean(-1), 8),
                heads=heads,
                confirmed=np.flatnonzero((lo > 1).all((0, 1))),
                reserve=ci(delta[8:, :, :, heads].mean(-1), 8) if heads.size else [],
                edit=ci((tv[:, 0] - tv[:, 1])[:, :, heads].mean(-1), 4)
                if heads.size
                else [],
            )
        )
    save("head_checks", out)
    save("path_checks", matrix)


def energy_uncertainty():
    # Paired lemma bootstrap, conditional on the fitted readers. Same weights across steps.
    mult = np.random.default_rng(6606).multinomial(70, np.ones(70) / 70, size=2000)
    out = {}
    for r in range(2):
        for b in [3, 7, 11]:
            key = f"{r}_{b}"

            def X(z):
                return z["x" + key].reshape(2, 150, 2, 384).astype(float)

            frozen = directions(X(state(29052)))[1]
            rows = []
            for s in S:
                z = state(s)
                g = z["g" + key].reshape(2, 150, 2, 384)[:, 80:].astype(float)
                row = []
                for u in [directions(X(z))[1], frozen]:
                    p = ((g @ u.T) ** 2).mean((0, 2))

                    def ce(x):
                        l = np.log2(x)
                        return l[..., 0] - l[..., 1:17].mean(-1)

                    row.append(np.r_[ce(p.mean(0)), ce(mult @ p)])
                rows.append(row)
            a = np.array(rows)
            maxerr = abs(a[:, :, 1:] - a[:, :, :1]).max((0, 1))
            half = np.quantile(maxerr, 1 - 0.05 / 6)
            out[key] = dict(
                simultaneous_half_width=half,
                curves=a[:, :, 0],
                pointwise=np.quantile(a[:, :, 1:], [0.025, 0.975], axis=2),
            )
    save("energy_ci", out)


if __name__ == "__main__":
    sensitivity()
    energy_uncertainty()
