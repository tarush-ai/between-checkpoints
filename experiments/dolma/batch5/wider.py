import tasks5 as tasks
from tasks5 import *
from scipy.stats import hypergeom


def wider():
    g = get("lock")
    a, b = [
        set(
            sorted(
                [k for k, v in enumerate(s["score"]) if v > 0],
                key=lambda k: -s["score"][k],
            )[:24]
        )
        for s in g["lock"]
    ]
    sets = dict(shared=sorted(a & b), io=sorted(a - b), agr=sorted(b - a))
    dist = np.array([1.0])
    for i in range(16):
        x, y = [sum(k // 12 == i for k in z) for z in [a, b]]
        dist = np.convolve(dist, hypergeom.pmf(np.arange(min(x, y) + 1), 12, x, y))
    return dict(
        sets=sets,
        expected=dist @ np.arange(len(dist)),
        p=dist[len(a & b) :].sum(),
        multiplicity=5,
    )


newframes = [
    "At the station, {} and {} were talking. {} handed a ticket to",
    "The {} just beyond the {}",
]


def newdata(r, t):
    rng = np.random.default_rng(528)
    a = names()
    rng.shuffle(a)
    b = [w for w in load("../nouns") if w not in ["river", "fence", "rock"]]
    rng.shuffle(b)
    items = np.array(a[40:184]).reshape(-1, 2)[:36].copy()
    items[:, 1] = np.roll(items[:, 1], 1)
    items = items.tolist() if not t else [w for w in b[92:] if w != "desk"][:36]
    p = []
    targets = []
    for item in items:
        if t == 0:
            for x, y in [item, item[::-1]]:
                for s, o in [(x, y), (y, x)]:
                    p.append(newframes[0].format(x, y, s))
                    targets.append([token(o), token(s)])
        else:
            for d in ["", "s"]:
                for s in ["", "s"]:
                    p.append(newframes[1].format(item + s, "desk" + d))
                    targets.append([token("is"), token("are")][:: -1 if s else 1])
    return items, list(map(enc, p)), torch.tensor(targets)


if __name__ == "__main__":
    tasks.data = newdata
    w = wider()
    save("wide", w)
    for st in [29052, 29042]:
        m = Decoder(st)
        for t in range(2):
            a = Test(m, 3, t)
            save(
                f"e{st}_3_{t}",
                dict(items=a.items, **a.test(get("lock")["lock"][t], w["sets"])),
            )
            print(st, t, flush=True)
