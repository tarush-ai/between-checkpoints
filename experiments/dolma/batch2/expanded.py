from base import *
import random
from collections import defaultdict


def cases(mode):
    rng = random.Random(66 + mode)
    nouns = json.loads((HERE / "nouns.json").read_text())
    rng.shuffle(nouns)
    a = []
    for j in range(240):
        w = nouns[j]
        v = nouns[(j + 53) % len(nouns)]
        # Local variable completion. Foil unbound, either variable can be the target.
        if mode == 0:
            s = f"def transform({w}):\n    return"
        elif mode == 1:
            s = f"def parse_{v}({w}):\n    return"
        else:
            s = f"def check_{v}({w}):\n    assert"
        a.append((s, " " + w, " " + v))
    b = []
    for i in range(2, 42):
        for j in range(1, 9):
            if mode == 0:
                s = f"{i}, {i + 1}, {i + 2},"
                ans = i + 3
            elif mode == 1:
                s = f"{i + j * 40}, {i + j * 40 + 1}, {i + j * 40 + 2},"
                ans = i + j * 40 + 3
            else:
                s = f"{i + j * 40} + 0 ="
                ans = i + j * 40
            b.append((s, " " + str(ans), " " + str(ans + rng.choice([-2, -1, 1, 2]))))
    c = []
    for j, w in enumerate(nouns):
        pl = j % 2
        s = ["One clue about the {}", "At present the {}", "Last year the {}"][
            mode
        ].format(w + pl * "s")
        if mode == 0:
            s = "The " + w + pl * "s" + " on display"
        c.append(
            (
                s,
                [" is", " are"][pl] if mode != 2 else [" was", " were"][pl],
                [" are", " is"][pl] if mode != 2 else [" were", " was"][pl],
            )
        )
    return [
        list(
            dict.fromkeys(
                (s, u, v) for s, u, v in z if len(enc(u)) == len(enc(v)) == 1 and u != v
            )
        )
        for z in [a, b, c]
    ]


def run(rows, units=None, rank=False):
    groups = defaultdict(list)
    res = torch.empty(len(rows))
    evidence = []
    for j, (s, a, b) in enumerate(rows):
        groups[len(enc(s))].append((j, enc(s), enc(a)[0], enc(b)[0]))
    for group in groups.values():
        for k in range(0, len(group), 32):
            ix, x, u, v = map(torch.tensor, zip(*group[k : k + 32]))
            vals = []

            def hook(i, old, y, p, A, q, key, h, z):
                if rank:
                    vals.append(
                        (
                            p[:, 1:]
                            * (
                                F.normalize(y[:, 1:] - h[:, 1:], dim=2)
                                @ m.layer(i, "ff_out")
                            )
                        ).flatten(0, 1)
                    )
                if units is not None:
                    p[:, :, units[i]] = 0
                    y.copy_(h + F.linear(p, m.layer(i, "ff_out")))

            z = m(x, hook)[:, -1]
            z = z * rms(z) * m.w["ln_f.weight"]
            res[ix] = (z * (m.w["ff_out.weight"][u] - m.w["ff_out.weight"][v])).sum(1)
            if rank:
                evidence.append(torch.stack(vals, 1))
    if rank:
        e = torch.cat(evidence)
        n = len(e)
        mu = e.mean(0)
        b = 1 + (e.var(0) * (n - 1) + n / (n + 1) * mu.square()) / 2
        return res, (
            mu * n / (n + 1)
            - student.ppf(0.95, 2 + n) * (b / ((1 + n / 2) * (n + 1))).sqrt()
        ).clamp_min(0)
    return res


def match(bases):
    pools = [set(range(len(z))) for z in bases]
    pairs = []
    for i in sorted(pools[0], key=lambda i: abs(float(bases[0][i]))):
        v = float(bases[0][i])
        if v <= 0.05:
            continue
        row = [i]
        for pool, z in zip(pools[1:], bases[1:]):
            if not pool:
                break
            k = min(pool, key=lambda k: abs(float(z[k]) - v))
            if float(z[k]) <= 0 or abs(float(z[k]) - v) > 0.45:
                break
            row.append(k)
        if len(row) == 3:
            pairs.append(row)
            for p, k in zip(pools, row):
                p.remove(k)
    return pairs


import keyword

pool = [
    v[1:]
    for v in vocab
    if v.startswith(" ")
    and v[1:].isalpha()
    and v[1:].islower()
    and v[1:].isascii()
    and 4 <= len(v) <= 9
    and v[1:] not in json.load(open("../nouns.json"))
    and not keyword.iskeyword(v[1:])
]
rng = random.Random(951)
rng.shuffle(pool)
pool = pool[560:]
rows = [[], [], []]
nouns = json.load(open("../nouns.json"))
for i in range(480):
    w, v = pool[2 * i : 2 * i + 2]
    rows[0].append((f"def normalize_{v}({w}):\n    return", " " + w, " " + v))
    j = 60 + i
    rows[1].append(
        (
            f"Numbers: {j - 3}, {j - 2}, {j - 1},",
            " " + str(j),
            " " + str(j + rng.choice([-2, -1, 1, 2])),
        )
    )
    pl = i % 2
    rows[2].append(
        (
            "At the moment the " + nouns[i % len(nouns)] + "s" * pl,
            [" is", " are"][pl],
            [" are", " is"][pl],
        )
    )
rows = [[r for r in group if len(enc(r[1])) == len(enc(r[2])) == 1] for group in rows]
sel = json.load(open("fixed_domain_choices.json"))
for step in [29052, 29042]:
    m = Decoder(step)
    base = [run(g) for g in rows]
    if step == 29052:
        pairs = match(base)
    ids = torch.tensor(pairs).T
    print(
        step,
        [len(q) for q in rows],
        [float((g > 0).float().mean()) for g in base],
        len(pairs),
        flush=True,
    )
    if not pairs:
        continue
    clean = torch.stack([y[ix] for y, ix in zip(base, ids)], 1)
    r = dict(
        n=len(pairs), pairs=pairs, clean=ci(clean), competence=[ci(y > 0) for y in base]
    )
    drops = []
    for j in range(3):
        units = torch.tensor(sel[str(j)])
        z = torch.stack(
            [run([rr[k] for k in ix], units) for rr, ix in zip(rows, ids)], 1
        )
        drops.append((clean > 0).float() - (z > 0).float())
    for j in range(2):
        d = drops[j]
        r[j] = ci(
            torch.column_stack(
                [d, d[:, j] - d[:, 1 - j], d[:, j] - drops[2][:, j], d[:, j] - d[:, 2]]
            ),
            0.025,
        )
    print(r[0], r[1], flush=True)
    write("expanded" + str(step), r)
