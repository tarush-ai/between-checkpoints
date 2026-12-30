from transfer3 import *
from itertools import product

for step in [29052, 29042]:
    for row in load("transfer" + str(step)):
        assert all(row["ci"][k][1] > 0 for k in [2, 8, 9, 10, 11, 13])
choice = max(load("transfer_lock"))
i = choice[2]


def run(m, V, start, n, coef):
    a, b, c = V
    P, T = prompts(start, n, 3)
    q, r, s = coef
    d = r * b + s * c - q * a
    vecs = [
        d,
        a,
        b,
        c,
        r * b + s * c + q * a,
        q * a + s * c - r * b,
        r * b + s * c,
        match(d, b),
        match(d, c),
        0,
    ]
    vals = [evaluate(m, P, T, i, v)[:, 0] for v in vecs]
    vals.extend(
        [
            (get(m, prompts(start, n, 3, 0, k)[0])[0].argmax(1) == T).float()
            for k in [1, 2]
        ]
    )
    z = torch.stack(vals, 1)
    return torch.cat([z, z[:, 0:1] - z[:, 1:10], z[:, 10:11] - z[:, 11:12]], 1)


def build(m):
    return [make(pair, row[2])[0] for pair, row in zip(vectors(m), choice[3])]


def test(label, start, n, coef):
    for step in [29052, 29042]:
        m = Decoder(step)
        v = build(m)
        z = torch.cat(
            [
                run(m, v, k, min(64, start + n - k), coef)
                for k in range(start, start + n, 64)
            ]
        )
        print(label, step, z.mean(0), flush=True)
        write(
            label + str(step), dict(raw=z.tolist(), ci=stats(z), sim=stats(z, 0.05 / 9))
        )


test("compose", 384, 128, [1, 1, 1])
m = Decoder(29052)
a, b, c = build(m)
p, t = prompts(192, 64, 3)
trials = []
for q, r, s in product([0.25, 0.5, 1, 1.5], [0.5, 1, 1.5, 2], [0.5, 1, 1.5, 2]):
    v = r * b + s * c - q * a
    trials.append([*evaluate(m, p, t, i, v).mean(0).tolist(), [q, r, s]])
write("compose_lock", trials)
print(max(trials), flush=True)
test("weighted", 512, 288, max(trials)[2])
