from common import *


def sample(seed, n):
    rng = np.random.default_rng(seed)
    a = torch.tensor(
        np.stack([rng.choice(np.arange(2, 50254), 38, replace=False) for _ in range(n)])
    )
    prompt = torch.cat([torch.full((n, 1), 50279), a[:, :24], a[:, :12]], 1)
    broken = prompt.clone()
    broken[:, -12:] = a[:, 24:36]
    return prompt, broken, a[:, 12], a[:, 36]


def test(ids, y, c, edit=None):
    direction = (m.w["ff_out.weight"][y] - m.w["ff_out.weight"][c]) * m.w["ln_f.weight"]
    scores = []
    direct = []
    norm = []

    def hook(i, old, x, p, A, q, k, h, heads):
        scores.append(A[:, :, -1, 13])
        w = m.layer(i, "attn_out")
        direct.append(((direction @ w) * heads[:, -1]).view(len(ids), 12, 32).sum(2))
        norm.append(heads[:, -1].view(len(ids), 12, 32).norm(dim=2))
        if edit and edit[0] == i:
            _, j, lag = edit
            s = slice(32 * j, 32 * j + 32)
            if lag:
                pos = 13 - lag
                v = F.linear(
                    old[:, pos] * rms(old[:, pos]) * m.layer(i, "attn_norm"),
                    m.layer(i, "att_proj")[768:][s],
                )
                delta = (v[torch.arange(len(ids)) ^ 1] - v) * A[:, j, 13, pos, None]
                loc = 13
            else:
                delta = -heads[:, -1, s]
                loc = -1
            x[:, loc] = mlp(m, i, h[:, loc] + F.linear(delta, w[:, s]))

    out = m(ids, hook)[:, -1]
    scale = rms(out)
    return (
        torch.stack(scores, 1),
        torch.stack(direct, 1) * scale[:, :, None],
        (out * direction * scale).sum(1),
        torch.stack(norm, 1),
    )


a, b, y, c = sample(703, 48)
m = Decoder(29052)
s, d, g, n = test(a, y, c)
t, e, f, _ = test(b, y, c)
print("competence", ci(g - f), flush=True)
ex = (s - t).mean(0)
lag = np.load(raw / "29052.npz")["lag"][:, 0].mean(1)
heads = sorted(
    [(float(ex[i, j]), i, j) for i, j in np.ndindex(16, 12) if ex[i, j] > 0.03],
    reverse=True,
)
print("match", heads, flush=True)
pool = []
for _, i, j in heads[:8]:
    loss = g - test(a, y, c, (i, j, 0))[2]
    ctrl = min(
        [k for k in range(12) if ex[i, k] < 0.03],
        key=lambda k: abs(float(n[:, i, k].mean() - n[:, i, j].mean())),
    )
    pool.append([float(loss.mean()), i, j, ctrl, float((d - e)[:, i, j].mean())])
print(pool, flush=True)
chosen = sorted(pool, reverse=True)[:2]
if not any(v[1:3] == [6, 11] for v in chosen):
    chosen.append(next(v for v in pool if v[1:3] == [6, 11]))
receiver = heads[0][1:]
i, j = receiver
send = []
for l, h in np.ndindex(i, 12):
    if lag[l, h] > 0.25:
        value = test(a, y, c, (l, h, 1))[0][:, i, j]
        send.append([float((s[:, i, j] - value).mean()), l, h])
_, l, h = max(send)
print("sender", l, h, send, flush=True)
write(
    "induction_choices",
    dict(match=heads, pool=pool, chosen=chosen, send=send, receiver=receiver),
)
for step in [29052, 29042]:
    m = Decoder(step)
    res = {}

    def add(k, x):
        res.setdefault(k, []).append(x)

    for seed in range(806, 814):
        a, b, y, c = sample(seed, 32)
        s, d, g, n = test(a, y, c)
        t, e, f, _ = test(b, y, c)
        add("competence", g - f)
        i, j = receiver
        add("receiver", s[:, i, j])
        add("broken", t[:, i, j])
        losses = []
        for z in (1, 2, 3):
            diff = s[:, i, j] - test(a, y, c, (l, h, z))[0][:, i, j]
            losses.append(diff)
            add("lag" + str(z), diff)
        for z in (2, 3):
            add("advantage" + str(z), losses[0] - losses[z - 1])
        for _, i, j, k, _ in chosen:
            key = f"{i}.{j}_"
            add(key + "match", s[:, i, j] - t[:, i, j])
            add(key + "direct", d[:, i, j])
            add(key + "direct_excess", d[:, i, j] - e[:, i, j])

            def ablate(head):
                return g - test(a, y, c, (i, head, 0))[2], f - test(
                    b, y, c, (i, head, 0)
                )[2]

            u, v = ablate(j)
            w, z = ablate(k)
            for label, val in dict(
                loss=u,
                broken=v,
                control=w,
                interaction=u - v,
                excess=u - v - w + z,
                vs_control=u - w,
            ).items():
                add(key + label, val)
        print(step, seed, flush=True)
    data = {
        k: ci(torch.cat(v).reshape(-1, 2).mean(1), 0.05 / len(chosen))
        for k, v in res.items()
    }
    print(data, flush=True)
    write("induction" + str(step), data)
