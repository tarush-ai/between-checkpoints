import tasks5 as tasks
from tasks5 import *


def select(a):
    damaged = {}
    a.eval([{k: 0 for k in a.primary}], damaged)

    def direct(c):
        return torch.cat(
            [
                c[192 + i] * (a.dir * rms(a.l.out) @ a.m.layer(i, "ff_out"))
                for i in range(12, 16)
            ],
            1,
        ).mean(0)

    u = direct(a.act)
    v = direct(damaged)
    return {
        name: (torch.minimum(sign * u, v - u)).topk(16).indices + 12 * 1536
        for name, sign in [("backup", 1), ("standing", -1)]
    }


frames5 = [
    "Inside the library, {} and {} were studying. {} handed a pen to",
    "The {} beside the large {}",
]


def fresh5(r, t):
    rng = np.random.default_rng(528)
    a = names()
    rng.shuffle(a)
    b = [w for w in load("../nouns") if w not in ["river", "fence", "rock"]]
    rng.shuffle(b)
    items = np.array(a[40:184]).reshape(-1, 2)[36:].copy()
    items[:, 1] = np.roll(items[:, 1], 3)
    items = items.tolist() if not t else [w for w in b[140:] if w != "boat"][:48]
    p = []
    targets = []
    for item in items:
        if t == 0:
            for x, y in [item, item[::-1]]:
                for s, o in [(x, y), (y, x)]:
                    p.append(frames5[0].format(x, y, s))
                    targets.append([token(o), token(s)])
        else:
            for d in ["", "s"]:
                for s in ["", "s"]:
                    p.append(frames5[1].format(item + s, "boat" + d))
                    targets.append([token("is"), token("are")][:: -1 if s else 1])
    return items, list(map(enc, p)), torch.tensor(targets)


def test(a, ks):
    masks = {
        i: torch.tensor([k % 1536 for k in ks if k // 1536 == i])
        for i in set(k // 1536 for k in ks)
    }

    def run(P, mode):
        act = []

        def edit(i, v, ff):
            if ff and i - 192 in masks:
                j = masks[i - 192]
                v = v.clone()
                act.append(
                    (
                        v[:, j]
                        * (a.dir * rms(a.l.out) @ a.m.layer(i - 192, "ff_out")[:, j])
                    ).sum(1)
                )
                if mode == "zero":
                    v[:, j] = 0
                if mode == "clamp":
                    v[:, j] = a.act[i][:, j]
            if not ff:
                for k, x in P.items():
                    if i == k - k % 12:
                        v = v.clone()
                        v[:, k % 12 * 32 : k % 12 * 32 + 32] = x
            return v

        z = a.l.run5(12, edit=edit)
        return (z * rms(z) * a.dir).sum(1), sum(act), (z * rms(a.l.out) * a.dir).sum(1)

    clean, base, _ = run({}, "")
    alone = run({}, "zero")[0]
    out = {"clean": clean, "alone": alone, "write": base}
    for name, dose in [("full", 1), ("half", 0.5), ("reverse", -0.5), ("sham", 0)]:
        P = {}
        for k in a.primary:
            v = a.act[k]
            w = v.roll(9, 1)
            P[k] = (1 - dose) * v
            if name == "sham":
                P[k] += (
                    w * (a.proj(k, v).norm(dim=1) / a.proj(k, w).norm(dim=1))[:, None]
                )
        hurt, b, z = run(P, "")
        both = run(P, "zero")[0]
        cl, _, f = run(P, "clamp")
        out[name] = torch.stack(
            [
                hurt,
                both,
                b,
                b - base,
                hurt - both,
                hurt - both - clean + alone,
                hurt - cl,
                z - f,
            ]
        )
    return out


if __name__ == "__main__":
    m = Decoder(29052)
    save("product_lock", [select(Test(m, 0, t)) for t in range(2)])
    tasks.data = fresh5
    for st in [29052, 29042]:
        m = Decoder(st)
        for t in range(2):
            a = Test(m, 4, t)
            out = dict(items=a.items)
            for k, v in get("product_lock")[t].items():
                out[k] = test(a, v)
            save(f"products{st}_{t}", out)
            print(st, t, flush=True)
