from base import *

# Registration before discovery. Descriptions are based on token strings, independent of activations.
roles = {
    "personal pronouns": "i we they he she you him her them us me",
    "possessive determiners": "my our their his her your its",
    "articles": "the a an",
    "coordinators": "and but or nor yet",
    "modals": "can could may might should would must will shall",
    "forms of be": "is am are was were been be being",
    "prepositions": "of on under at in by for from with into about between through over after before to",
    "sentence terminators": ". ! ?",
    "internal separators": ", ; :",
    "opening delimiters": "( [ {",
    "closing delimiters": ") ] }",
    "question words": "who what where when why how which",
    "weekdays": "monday tuesday wednesday thursday friday saturday sunday",
    "months": "january february march april may june july august september october november december",
    "number words": "one two three four five six seven eight nine ten",
    "negation": "not no never neither",
}
lut = torch.tensor(
    [
        [w.lower().strip() in r.split() for r in roles.values()] + [w.strip().isdigit()]
        for w in vocab
    ]
)
labels = list(roles) + ["numerals"]


def collect(m, b, sel=None):
    result = []
    for q in b.split(16):
        out = []

        def hook(i, old, x, p, *args):
            if i > 6:
                return
            if sel is not None:
                p = p[:, :, sel[i] + [0] * (max(map(len, sel)) - len(sel[i]))]
            for sign in [1, -1]:
                val, pos = (sign * p[:, 2:]).max(1)
                out.extend([val, q.gather(1, pos + 2)])

        m(q, hook)
        result.append(torch.stack(out).view(7, 2, 2, len(q), -1))
    return torch.cat(result, 3)


disc = fresh()[:384, :64]
m = Decoder(29052)
a = collect(m, disc)
options = []
for i in range(7):
    scores = []
    for j in [0, 1]:
        val, ids = a[i, j]
        idx = val.topk(48, 0).indices
        tokids = ids.gather(0, idx).long()
        r = lut[tokids].float().mean(0)
        strength = val.gather(0, idx).mean(0)
        scores.append((r, strength))
    for u in range(1536):
        r, s = scores[0]
        t, z = scores[1]
        l = int(r[u].argmax())
        k = int(t[u].argmax())
        if k == l or min(s[u], z[u]) <= 0:
            continue
        options.append((min(float(r[u, l]), float(t[u, k])), i, u, l, k))
sel = [[] for _ in range(7)]
choices = []
for q, i, u, l, k in sorted(options, reverse=True):
    if any(l == c[2] and k == c[3] for c in choices):
        continue
    matches = []
    for j in range(2):
        v = a[i, j, 0].topk(48, 0).values.mean(0)
        matches.append((v - v[u]).abs().argsort()[1:11].tolist())
    sel[i].extend([u] + sum(matches, []))
    choices.append([i, u, l, k, matches, q])
    if len(choices) == 8:
        break
print([(i, u, labels[l], labels[k], q) for i, u, l, k, _, q in choices], flush=True)
write("role_choices", dict(choices=choices, labels=labels, rules=roles))
for step in [29052, 29042]:
    m = Decoder(step)
    b = fresh()[1792:2304, :64]
    res = {}
    # Labels scored by the same fixed rule for every position before selecting tails.
    rubric = lut[b]
    a = collect(m, b, sel)
    for i, u, l, k, ctl, q in choices:
        r = []
        for j, role in enumerate([l, k]):

            def tail(v):
                val, ids = a[i, j, :, :, sel[i].index(v)]
                ix = val.topk(64).indices
                assert val[ix].min() > 0
                return ix, lut[ids[ix].long(), role].float()

            ix, y = tail(u)
            other = 1 - j
            opposite = a[i, other, :, :, sel[i].index(u)]
            neg = lut[opposite[1, opposite[0].topk(64).indices].long(), role].float()
            null = [tail(v) for v in ctl[j]]
            # Paired host bootstrap over frozen tail memberships.
            arr = torch.zeros(512, 3, 2)
            for h, (idx, t) in enumerate(
                [(ix, y), (opposite[0].topk(64).indices, neg)] + null
            ):
                arr[idx, min(h, 2), 0] += t
                arr[idx, min(h, 2), 1] += 1
            rng = np.random.default_rng(7)
            w = rng.multinomial(512, np.ones(512) / 512, 5000)
            z = (w @ arr.numpy().reshape(512, 6)).reshape(-1, 3, 2)
            s = z[:, :, 0] / z[:, :, 1]
            r.append(
                dict(
                    role=labels[role],
                    precision=float(y.mean()),
                    opposite=float(neg.mean()),
                    matched=float(torch.cat([t for _, t in null]).mean()),
                    bounds=np.quantile(
                        np.c_[s[:, 0], s[:, 0] - s[:, 1], s[:, 0] - s[:, 2]],
                        [0.025 / 16, 1 - 0.025 / 16],
                        axis=0,
                    ).tolist(),
                    hosts=ix.tolist(),
                )
            )
        res[f"{i}.{u}"] = r
    write("poles" + str(step), res)
