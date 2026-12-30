from base import *
import re

old = set(names() + re.findall("[A-Z][a-z]+", (HERE / "batch3/slotfix.py").read_text()))
labels = [
    s[1:]
    for s in vocab
    if re.fullmatch(" [A-Z][a-z]{3,7}", s) and s[1:] not in old and one(s[1:])
]
np.random.default_rng(477).shuffle(labels)
objects = """cup plate bowl fork knife spoon bottle glass pot pan lid jug chair table desk bench bed sofa couch shelf lamp clock mirror carpet mat pillow blanket towel basket bag box book notebook pencil pen brush tool hammer drill nail screw bolt wheel tire bike car truck train boat plane ship bus ball bat racket glove shoe boot shirt coat hat jacket belt skirt dress sock ring watch necklace key lock chain phone camera radio television screen monitor printer keyboard mouse computer laptop tablet card ticket stamp envelope letter coin dollar note rock stone brick stick branch leaf flower seed apple orange banana peach lemon tomato potato carrot egg cake cookie sandwich candle guitar drum piano violin toy doll puzzle flag sign poster picture painting photo button cable wire plug battery motor engine pump wheel fan pipe rope hook ladder bucket bottle vase jar can tray package suitcase helmet shield mask map newspaper magazine file folder tape disk video record film ribbon bottle cap wallet purse pad frame brush window door fence gate tower house cabin tent store shop factory bridge castle wall tree bush plant cloud star planet island mountain lake river hill garden field road path tunnel""".split()
objects = list(dict.fromkeys(filter(one, objects)))
np.random.default_rng(4129).shuffle(objects)


def panel(task, k, pairs):
    P = []
    T = []
    loc = []
    for a, b in pairs:
        if task == "bind":
            for u, v in [("red", "blue"), ("blue", "red")]:
                for swap in [0, 1]:
                    for j, z in enumerate([a, b]):
                        action = ["keep", "swap"][swap]
                        s = [
                            f"Player {a} has the {u} card. Player {b} has the {v} card. They {action} cards. Now player {z} has the",
                            f"Code {a}: {u}. Code {b}: {v}. Operation: {action}. Result for code {z}:",
                            f"Team {a} wears {u}. Team {b} wears {v}. The teams {action} colors. After that, team {z} wears",
                        ][k]
                        P.append(s)
                        T.append([token(w) for w in ([v, u] if j ^ swap else [u, v])])
                        loc.append(-1)
        else:
            for u, v in [(a, b), (b, a)]:
                for mode in range(4):
                    # paired repetition vs distinct, coordinated single uses two modifiers
                    start = [
                        f"I saw the {u} and the {v}",
                        f"I found the {u} and the {v}",
                    ][k]
                    if mode == 0:
                        start = [
                            f"I saw the very old {v}",
                            f"I found the very old {v}",
                        ][k]
                    if mode > 1:
                        start = [
                            f"I saw the {u if mode == 3 else v}. I also saw the {v}",
                            f"I found the {u if mode == 3 else v}. I also found the {v}",
                        ][k]
                    loc.append(len(enc(start)))
                    P.append(
                        start + [". On closer inspection,", ". To my surprise,"][k]
                    )
                    T.append(
                        [
                            token(w)
                            for w in (["they", "it"] if mode % 2 else ["it", "they"])
                        ]
                    )
    X, t = ids(P)
    if task == "bind":
        assert t.unique().numel() == 1
    return X, t, torch.tensor(T), torch.tensor(loc)


def run(m, p, site, mask=None, fit=False):
    X, t, T, l = p
    out = []
    scores = []
    for x, end, a, loc in zip(X.split(64), t.split(64), T.split(64), l.split(64)):
        r = torch.arange(len(x))
        pos = end if site != "assembly" else loc
        other = r ^ 1
        vals = []

        def hook(i, o, y, P, A, q, k, h, V):
            if fit:
                V.retain_grad()
                vals.append(V)
            elif mask and i in mask:
                w = m.layer(i, "attn_out")
                v = V[r, pos]
                delta = torch.zeros_like(v).view(len(r), 12, 32)
                delta[:, mask[i]] = (v[other] - v).view_as(delta)[:, mask[i]]
                y[r, pos] = mlp(m, i, h[r, pos] + F.linear(delta.flatten(1), w))

        with torch.set_grad_enabled(fit):
            y = m(x, hook, hidden=m.w["wte.weight"][x].requires_grad_(fit))[r, end]
            d = (m.w["ff_out.weight"][a[:, 0]] - m.w["ff_out.weight"][a[:, 1]]) * m.w[
                "ln_f.weight"
            ]
            z = (y * rms(y) * d).sum(1)
            if fit:
                z.sum().backward()
                scores.append(
                    torch.stack(
                        [
                            ((v[r, pos] - v[other, pos[other]]) * v.grad[r, pos])
                            .reshape(len(x), 12, 32)
                            .sum(2)
                            for v in vals
                        ],
                        1,
                    ).detach()
                )
        out.append(z.detach())
    return torch.cat(out).view(-1, 2, 4), torch.cat(scores).mean(0) if fit else None


def mask(j):
    a = {}
    for h in j:
        a.setdefault(int(h) // 12, []).append(int(h) % 12)
    return a


if __name__ == "__main__":
    print(len(objects))
    for task, items, n in [
        ("bind", labels, 48),
        ("plural", objects, len(objects) // 4),
    ]:
        for k in range(3 if task == "bind" else 2):
            pairs = list(zip(items[::2], items[1::2]))[k * n : (k + 1) * n]
            train = pairs[:12]
            test = pairs[12:]
            m = Decoder(29052)
            p = panel(task, k, train)
            lock = {}
            for site in ["query"] if task == "bind" else ["assembly", "retrieval"]:
                z, score = run(m, p, site, fit=True)
                best = score.flatten().argsort(descending=True)[:4].tolist()
                ctrl = [
                    j // 12 * 12
                    + min(
                        [h for h in range(12) if j // 12 * 12 + h not in best],
                        key=lambda h: abs(h - j % 12),
                    )
                    for j in best
                ]
                lock[site] = [best, ctrl]
            tag = task + str(k)
            write(tag + "lock", dict(pairs=pairs, heads=lock, train=ci(z.mean(1))))
            for step in [29052, 29042]:
                m = Decoder(step)
                p = panel(task, k, test)
                z, _ = run(m, p, "base")
                out = dict(n=len(test), base=ci(z.mean(1)), byorder=ci(z))
                for site, (j, c) in lock.items():
                    a, _ = run(m, p, site, mask(j))
                    b, _ = run(m, p, site, mask(c))
                    out[site] = dict(
                        patch=ci(a.mean(1)),
                        control=ci(b.mean(1)),
                        excess=ci((b - a).mean(1)),
                    )
                print(tag, step, np.array(out["base"])[:, 0], flush=True)
                write(tag + str(step), out)
