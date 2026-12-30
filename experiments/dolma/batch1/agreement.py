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


set_model(29052)
v, z, start = capture(nouns[:48], ["The {} near the {}"])
base = margin(z)
torch.testing.assert_close(replay(v, start), base, atol=0.0001, rtol=0.001)
print("competence", summarize(base, 48), flush=True)
# Gradient of the final-query replay with respect to each head write.
with torch.enable_grad():
    q = v.clone().requires_grad_()
    replay(q, start).sum().backward()
    scores = (
        ((v - v[torch.arange(len(v)) ^ 1]) * q.grad)
        .view(len(v), 16, 12, 32)
        .sum(-1)
        .mean(0)
    )
order = [divmod(int(i), 12) for i in scores.flatten().argsort(descending=True)]
trials = {}
for size in [1, 2, 4, 8, 12, 16, 24, 32]:
    y = swap(order[:size])
    trials[size] = y.view(-1, 4, 2).mean(0).tolist()
print(trials, flush=True)
size = next(
    (n for n, t in trials.items() if np.max(t) < -0.25),
    min(trials, key=lambda n: np.max(trials[n])),
)
group = order[:size]
control = []
rng = np.random.default_rng(151)
for i, j in group:
    opts = [(i, k) for k in range(12) if (i, k) not in group + control]
    control.append(opts[rng.integers(len(opts))])
write(
    "agreement_choices",
    dict(
        group=group,
        control=control,
        trials=trials,
        scores=scores.tolist(),
        distractors=distractors,
    ),
)
print(group, flush=True)
for step in [29052, 29042]:
    set_model(step)
    data = {}
    for name, templates, words in [
        ("test", ["The {} beside the {}", "The {} behind the {}"], nouns[48:176]),
        (
            "repair",
            ["The {}, unlike the {},", "The {}, along with the {},"],
            nouns[176:],
        ),
    ]:
        v, z, start = capture(words, templates)
        base = margin(z)
        torch.testing.assert_close(replay(v, start), base, atol=0.0001, rtol=0.001)
        print(step, name, "base", base.reshape(-1, 4, 2).mean(0), flush=True)
        data[name] = dict(templates=templates, n=len(words))
        for label, y in [
            ("base", base),
            ("swap", swap(group)),
            ("control", swap(control)),
            ("single", swap([(12, 7)])),
            ("complement", swap(group, "complement")),
            ("mean", swap(group, "mean")),
        ]:
            data[name][label] = summarize(y, len(words))
            print(
                label,
                np.round(y.reshape(-1, 4, 2).mean(0).numpy(), 2).tolist(),
                flush=True,
            )
    write("agreement" + str(step), data)
