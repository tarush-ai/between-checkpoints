from common import *
from vector import lists
from people import N


def coords(seq, width=1536):
    return [list(divmod(x, width)) for x in seq]


def wilson(k, n):
    p = k / n
    z = 1.95996398454
    a = (p + z * z / (2 * n)) / (1 + z * z / n)
    d = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [p, a - d, a + d]


choice = max(load("transfer_lock"))
loc = dict(
    M013=load("final_lock")[0],
    M017=coords([20695, 24547]),
    M020=load("sink_lock")[0],
    M023=load("routing_lock")[1],
    M024=[coords(row[2][4], 12) for row in choice[3]],
    M025=max(load("compose_lock"))[2],
    M027=coords(load("sound_lock")[0]),
    M028=[
        dict(fact=p, units=coords(u))
        for p, u in zip(load("specific_lock")["items"], load("specific_lock")["units"])
    ],
    M029=None,
    M030=load("slotfix_lock")[0],
)
write("locations", loc)
write("panels", dict(names=N.tolist(), lists=lists.tolist()))
for step in [29052, 29042]:

    def get(k):
        return load(k + str(step))

    d = torch.cat([torch.tensor(get(k)["raw"]) for k in ["specific", "travel"]])
    x = d[:, :, 0]
    assert x.sum(0).min() > 0
    y = (d * x[:, :, None]).sum(0) / x.sum(0)[:, None]
    h = np.array(get("hops"))
    b = np.array(get("bridges"))
    hits = int(b.any(2).all(1).sum())
    write(
        "audit" + str(step),
        dict(
            correct_only=stats(y),
            qualified_per_fact=x.sum(0).tolist(),
            chains=hits,
            states=int(h[0].any(0).sum()),
            state_bound=wilson(0, 50),
            landmark_bound=wilson(hits, 40),
            natural=wilson(get("natural")["hits"][0], get("natural")["n"]),
            controlled=wilson(get("sound")["hits"], 128),
            slots=[
                wilson(sum(r[2] == 1 for r in row["raw"]), len(row["raw"]))
                for row in get("slotfix")
            ],
        ),
    )
