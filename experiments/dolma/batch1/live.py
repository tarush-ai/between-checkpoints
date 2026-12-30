from common import *

nouns = [
    w
    for w in json.loads((HERE / "nouns.json").read_text())
    if w not in ("river", "tree")
]
distractors = ["river", "rivers", "tree", "trees"]


def capture(words, templates):
    cache = []
    base = []
    starts = []
    for pat in templates:
        ids = [
            enc(pat.format(w + s, d))
            for w in words
            for d in distractors
            for s in ["", "s"]
        ]
        assert len(set(map(len, ids))) == 1
        for b in torch.tensor(ids).split(128):
            a = []
            starts.append(m.w["wte.weight"][b[:, -1]])

            def hook(i, old, x, p, A, q, k, h, v):
                a.append(v[:, -1].clone())

            z = m(b, hook)[:, -1]
            cache.append(torch.stack(a, 1))
            base.append(z)
    return torch.cat(cache), torch.cat(base), torch.cat(starts)


def margin(x):
    return (x * rms(x) * direction).sum(-1).reshape(-1, 2) * torch.tensor([1, -1])


def replay(heads, start):
    x = start
    for i in range(16):
        x = mlp(m, i, x + F.linear(heads[:, i], m.layer(i, "attn_out")))
    return margin(x)


def swap(group, mode="swap"):
    mask = torch.zeros(16, 12, dtype=torch.bool)
    for i, j in group:
        mask[i, j] = True
    src = v[torch.arange(len(v)) ^ 1]
    if mode == "mean":
        src = (v + src) / 2
    if mode == "complement":
        mask = ~mask
    return replay(torch.where(mask.repeat_interleave(32, 1), src, v), start)


def summarize(y, n):
    q = y.reshape(-1, n, 4, 2)
    return dict(
        by_distractor=ci(q.mean(0)),
        by_template=[ci(t.mean(1)) for t in q],
        overall=ci(q.mean((0, 2))),
        accuracy=(q > 0).float().mean((0, 1)).tolist(),
    )


def set_model(step):
    global m, direction
    m = Decoder(step)
    direction = m.w["ln_f.weight"] * (
        m.w["ff_out.weight"][enc(" is")[0]] - m.w["ff_out.weight"][enc(" are")[0]]
    )


choices = json.loads((D / "agreement_choices.json").read_text())
for step in [29052, 29042]:
    set_model(step)
    results = {}
    for name in ["test", "repair"]:
        templates = json.loads((D / "agreement29052.json").read_text())[name][
            "templates"
        ]
        words = nouns[48:176] if name == "test" else nouns[176:]
        r = {}
        for pat in templates:
            ids = torch.tensor(
                [
                    enc(pat.format(w + s, d))
                    for w in words
                    for d in distractors
                    for s in ["", "s"]
                ]
            )
            for b in ids.split(128):
                clean = {}

                def record(i, old, x, p, A, q, k, h, v):
                    clean[i] = v[:, -1].clone()

                base = margin(m(b, record)[:, -1])
                for label in ["group", "control"]:

                    def patch(i, old, x, p, A, q, k, h, v):
                        for l, j in choices[label]:
                            if i != l:
                                continue
                            s = slice(j * 32, j * 32 + 32)
                            delta = clean[i][torch.arange(len(b)) ^ 1, s] - v[:, -1, s]
                            x[:, -1] = mlp(
                                m,
                                i,
                                h[:, -1]
                                + F.linear(delta, m.layer(i, "attn_out")[:, s]),
                            )

                    r.setdefault(label, []).append(margin(m(b, patch)[:, -1]))
        results[name] = {}
        for k, a in r.items():
            z = torch.cat(a)
            results[name][k] = dict(
                **summarize(z, len(words)),
                cells=[ci(t) for t in z.reshape(-1, len(words), 4, 2)],
            )
            print(step, name, k, z.reshape(-1, 4, 2).mean(0), flush=True)
    write("live" + str(step), results)
