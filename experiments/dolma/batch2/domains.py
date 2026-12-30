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
            s = f"for {w} in records:\n    print("
        else:
            s = f"def get_{v}({w}):\n    if"
        a.append((s, (" " if mode != 1 else "") + w, (" " if mode != 1 else "") + v))
    b = []
    for i in range(2, 42):
        for j in range(1, 9):
            if mode == 0:
                s = f"{i} + {j} ="
                ans = i + j
            elif mode == 1:
                s = f"What is {i + 40} + {j}? {i + 40} + {j} ="
                ans = i + 40 + j
            else:
                s = f"{i + 80} - {j} ="
                ans = i + 80 - j
            b.append((s, " " + str(ans), " " + str(ans + rng.choice([-2, -1, 1, 2]))))
    c = []
    for j, w in enumerate(nouns):
        pl = j % 2
        s = ["One clue about the {}", "Apparently the {}", "Yesterday the {}"][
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
            if float(z[k]) <= 0 or abs(float(z[k]) - v) > 0.20:
                break
            row.append(k)
        if len(row) == 3:
            pairs.append(row)
            for p, k in zip(pools, row):
                p.remove(k)
    return pairs


selections = {}
matches = {}
for step in [29052, 29042]:
    m = Decoder(step)
    res = {}
    train = [run(r, rank=True) for r in cases(0)]
    print(
        "discovery",
        [(len(y), float((y > 0).float().mean())) for y, c in train],
        flush=True,
    )
    if step == 29052:
        for j in range(2):
            a = train[j][1].clone()
            for k in range(3):
                if k != j:
                    a.scatter_(1, train[k][1].topk(154).indices, -torch.inf)
            selections[j] = a.topk(16).indices
        selections[2] = torch.stack(
            [
                torch.randperm(1536, generator=torch.Generator().manual_seed(158 + i))[
                    :16
                ]
                for i in range(16)
            ]
        )
        write("domain_choices", {j: v.tolist() for j, v in selections.items()})
    for mode in [1, 2]:
        rows = cases(mode)
        base = [run(r) for r in rows]
        acc = [ci(y > 0) for y in base]
        print("base", mode, [len(y) for y in base], acc, flush=True)
        if step == 29052:
            matches[mode] = match(base)
        pairs = matches[mode]
        r = dict(accuracy=acc, pairs=pairs)
        res[mode] = r
        if len(pairs) < 20:
            continue
        ids = torch.tensor(pairs).T
        clean = torch.stack([y[ix] for y, ix in zip(base, ids)], 1)
        r["clean"] = ci(clean)
        r["n"] = len(pairs)
        for size in [4, 16]:
            drops = []
            for j, units in selections.items():
                z = torch.stack(
                    [
                        run([rr[k] for k in ix], units[:, :size])
                        for rr, ix in zip(rows, ids)
                    ],
                    1,
                )
                drops.append((clean > 0).float() - (z > 0).float())
            for j in range(2):
                d = drops[j]
                r[f"{j}-{size}"] = ci(
                    torch.column_stack(
                        [
                            d,
                            d[:, j] - d[:, 1 - j],
                            d[:, j] - drops[2][:, j],
                            d[:, j] - d[:, 2],
                        ]
                    ),
                    0.05 / 8,
                )
                print(step, mode, j, size, r[f"{j}-{size}"], flush=True)
    write("domains" + str(step), res)
