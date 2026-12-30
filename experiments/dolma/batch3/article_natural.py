from article import *

group, ctrl, words = load("sound_lock")
hubs = load("article_search")["hubs"]
contexts = []
for i, row in enumerate(fresh()[1472:], 1472):
    k = (row == token("an")).nonzero().flatten()
    if (k >= 15).any():
        contexts.append([i, int(k[k >= 15][0])])
write("natural_lock", contexts)
x = torch.stack(
    [
        fresh_row[j - 15 : j + 1]
        for fresh_row, (_, j) in zip(fresh()[[k for k, j in contexts]], contexts)
    ]
)
for step in [29052, 29042]:
    m = Decoder(step)
    a = attrib(m, x)
    eligible = torch.tensor(np.isin(a, group).any(1))
    z = torch.stack(
        [
            torch.cat([evals(m, b, c, hubs) for b in x.split(24)])
            for c in [group, ctrl[0]]
        ]
    )
    hits = torch.stack([passes(row) for row in z])
    hits[0] &= eligible
    out = dict(
        n=len(x),
        eligible=int(eligible.sum()),
        hits=hits.sum(1).tolist(),
        advantage=stats(hits[0].float() - hits[1].float()),
        kl=stats(z[0]),
    )
    print(step, out, flush=True)
    write("natural" + str(step), out)
