from analyze import *


def maps(z):
    return np.stack([z[f"map{i}"] for i in range(1, 16)], 1).reshape(5, 15, 144)


def matching(m):
    groups = []
    for sign in [1, -1]:
        pairs = []
        for l in range(15):
            z = m[1, l]
            f = np.column_stack([np.log(m[2:4, l].T), m[4, l]])
            neutral = np.where(abs(z) < 1)[0]
            if not len(neutral):
                continue
            for j in np.where(sign * z >= 2)[0]:
                d = np.linalg.norm(f[neutral] - f[j], axis=1)
                k = d.argmin()
                pairs.append([l * 144 + j, l * 144 + neutral[k], d[k]])
        groups.append(np.array(pairs))
    return groups


def process():
    groups = matching(maps(state(29052)))
    save("matches", groups)
    result = []
    geom = []
    for s in S:
        z = state(s)
        m = maps(z)
        a = m[1].ravel()
        path = np.stack(
            [
                np.concatenate([z[f"path{i}_{l}"] for l in range(64, 576, 64)], -1)
                for i in range(1, 16)
            ],
            1,
        ).reshape(3, -1, 512)
        rec = dict(
            step=s, counts=[int((a * sign >= 2).sum()) for sign in [1, -1]], edges=[]
        )
        for pairs in groups:
            j, k = pairs[:, :2].astype(int).T
            raw = m.reshape(5, -1)
            edge = dict(
                n=len(j),
                balance=(raw[:, j] - raw[:, k]).mean(1),
                distance=np.quantile(pairs[:, 2], [0.5, 0.95, 1]),
                rounds=[],
            )
            for r in range(2):
                p = path[:, :, 256 * r : 256 * (r + 1)]
                v = p[:, j].mean(1)
                w = p[:, k].mean(1)
                edge["rounds"].append(
                    dict(
                        target=v.mean(1),
                        control=w.mean(1),
                        relative=ci((v / w - 1).T, 104),
                        diff=ci((v - w).T, 104),
                    )
                )
            rec["edges"].append(edge)
        result.append(rec)
        pr = (
            np.array(
                [
                    [[z[f"pr{i}_{d}_{rr}"] for i in range(16)] for d in range(2)]
                    for rr in range(2)
                ]
            )
            .transpose(3, 0, 1, 2, 4)
            .reshape(16, 2, 2, 192)
        )
        tv = (
            np.array([[z[f"tv{i}_{d}"] for i in range(16)] for d in range(2)])
            .transpose(3, 2, 0, 1, 4)
            .reshape(576, 2, 2, 192)[64:]
        )
        if not s:
            start = pr
        obj = dict(step=s, rounds=[])
        for r in range(2):
            u = slice(8 * r, 8 * r + 8)
            v = slice(256 * r, 256 * r + 256)
            diff = pr[u] - start[u]
            obj["rounds"].append(
                dict(
                    pr=pr[u].mean((0, 3)),
                    delta=ci(diff.mean(3), 208),
                    joint=((diff.mean(0)[:, 0] >= 1) & (diff.mean(0)[:, 1] <= -1)).sum(
                        1
                    ),
                    tv=tv[v].mean((0, 3)),
                    excess=ci((tv[v, 0] - tv[v, 1]).mean(-1), 104),
                )
            )
        geom.append(obj)
    save("M066", geom)
    save("M069", result)


if __name__ == "__main__":
    process()
