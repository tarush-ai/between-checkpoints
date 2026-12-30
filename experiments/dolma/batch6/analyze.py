from core import *
from scipy.stats import t
from scipy.special import softmax

S = sorted(steps)


def ci(x, n=1):
    x = np.array(x, float)
    m = x.mean(0)
    d = t.ppf(1 - 0.025 / n, len(x) - 1) * x.std(0, ddof=1) / len(x) ** 0.5
    return np.stack([m, m - d, m + d], -1).round(7).tolist()


def save(f, a):
    json.dump(
        a,
        open(f + ".json", "w"),
        allow_nan=False,
        indent=1,
        default=lambda x: x.tolist(),
    )


def state(s):
    return np.load(f"s{s}.npz", allow_pickle=False)


def words(z):
    lp = np.stack([z["lp" + str(b)] for b in [None, 7, 12]], -1)
    strict = [
        re.match(r"\s*([^\W\d_]+)", tok.decode(x.tolist(), skip_special_tokens=False))
        for x in z["greedy"]
    ]
    word = [
        re.match(
            r"\s*[\x22\x27“‘«]?\s*([^\W\d_]+)",
            tok.decode(x.tolist(), skip_special_tokens=False),
        )
        for x in z["greedy"]
    ]
    strict = np.array([m[1].lower() if m else "" for m in strict]).reshape(77, 2, 2)
    word = np.array([m[1].lower() if m else "" for m in word]).reshape(77, 2, 2)
    ans = np.array([p[:2] for p in items["translation"]])
    tr = lp[:308].reshape(77, 2, 2, 3, 3)
    gap = tr[:, :, :, 0] - tr[:, :, :, 1]
    specificity = gap[:, :, 0] - gap[:, :, 1]
    A = dict(
        strict_translation=strict[:, :, 0] == ans[:, ::-1],
        strict_copy=strict[:, :, 0] == ans,
        other=(word[:, :, 0] != ans[:, ::-1]) & (word[:, :, 0] != ans),
        correct=word[:, :, 0] == ans[:, ::-1],
        copy=word[:, :, 0] == ans,
        foil=tr[:, :, 0, 0, 0] - tr[:, :, 0, 2, 0],
        gap=gap[:, :, 0, 0],
        cost=specificity[:, :, :1] - specificity[:, :, 1:],
    )
    v = lp[308:596].reshape(48, 2, 3, 3, 3)
    ex = v[:, 0, :, 0] - v[:, 0, :, 1]
    reg = v[:, 1, :, 0] - v[:, 1, :, 1]
    spec = ex[:, 0] - ex[:, 2]
    B = dict(
        regular=reg[:, 0, 0] - reg[:, 1, 0],
        error=ex[:, 0, 0] < 0,
        exception=ex[:, 0, 0],
        overlift=(v[:, 0, 0, 1, 0] - v[:, 0, 0, 2, 0])
        - (v[:, 0, 1, 1, 0] - v[:, 0, 1, 2, 0]),
        cost=spec[:, :1] - spec[:, 1:],
    )
    labels = np.array([enc(" " + s)[0] for s, *_ in items["facts"]])
    top = z["top"][596:].reshape(40, 3, 2)
    valid = np.isin(top, labels)
    hit = top == labels[:, None, None]
    log = z["state_lp"][596:].reshape(40, 3, 2, 40)
    probs = np.exp(log)
    c = probs[np.arange(40), :, :, np.arange(40)]
    C = dict(
        exact=hit,
        wrong=valid & ~hit,
        typed=valid,
        mass=probs.sum(-1),
        correct_mass=c,
        conditional_wrong=1 - c / probs.sum(-1),
        both=hit.all(-1),
    )
    return A, B, C


def behavioral():
    data = [words(state(s)) for s in S]
    save("prompts", language())
    for i in range(3):
        output = []
        for r in range(2):
            sl = [
                slice(13 + 32 * r, 45 + 32 * r),
                slice(8 + 20 * r, 28 + 20 * r),
                slice(None),
            ][i]

            def choose(a):
                if i == 2:
                    a = a[:, 1 + r]
                    if a.ndim > 1:
                        a = a.mean(1)
                return a[sl].astype(float)

            series = {
                k: np.stack([choose(row[i][k]) for row in data]) for k in data[0][i]
            }
            o = dict(
                means={k: a.mean(1) for k, a in series.items()},
                end={k: ci(a[-1], 16) for k, a in series.items()},
                change={k: ci(a[-1] - a[2], 16) for k, a in series.items()},
            )
            if i == 0:
                mask = np.array(
                    [
                        sim < 0.5
                        and abs(l - m) <= 1
                        and abs(math.log((c + 1) / (d + 1))) <= math.log(10)
                        for _, _, c, d, l, m, sim in items["translation"][sl]
                    ]
                )
                o["matched"] = dict(
                    ids=np.flatnonzero(mask),
                    changes={
                        k: (a[-1] - a[2])[mask].mean(0) for k, a in series.items()
                    },
                )
            if i == 1:
                from inputs6 import irregular, pair

                vowel = [w for w, _ in pair(irregular)[:32]]
                mask = np.array([v[0] in vowel for v in items["verbs"][sl]])
                o["subclasses"] = [
                    dict(
                        n=int(m.sum()),
                        early=series["error"][2, m].mean(),
                        late=series["error"][-1, m].mean(),
                    )
                    for m in [mask, ~mask]
                ]
            if i == 2:
                weak = ~data[2][2]["exact"][:, 0].any(-1)
                o["weak"] = np.flatnonzero(weak)
                o["weak_wrong"] = series["conditional_wrong"][:, weak].mean(1)
                a = o["means"]
                o["plateaus"] = []
                for j in range(3, len(S) - 2):
                    band = a["exact"][j - 3 : j + 1]
                    if (
                        a["typed"][j - 3] >= 0.2
                        and S[j] - S[j - 3] >= 3750
                        and np.ptp(band) <= 0.05 + 1e-9
                    ):
                        hits = [
                            k
                            for k in range(j + 1, len(S) - 2)
                            if min(a["exact"][k : k + 2]) >= band.mean() + 0.1 - 1e-9
                        ]
                        o["plateaus"].append(
                            [
                                S[j - 3],
                                S[j],
                                band.mean(),
                                [S[k] for k in hits],
                                None
                                if not hits
                                else o["weak_wrong"][hits[0]]
                                - o["weak_wrong"][j - 3 : j + 1].mean(),
                            ]
                        )
            output.append(o)
        save(f"M06{i + 2}", dict(steps=S, rounds=output))


if __name__ == "__main__":
    behavioral()
