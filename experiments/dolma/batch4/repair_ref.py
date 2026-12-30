from reference import *


def boxes(pairs, fmt):
    P = []
    T = []
    for a, b in pairs:
        for u, v in [("book", "pen"), ("pen", "book")]:
            for sw in [0, 1]:
                for j, z in enumerate([a, b]):
                    act = ["keep", "swap"][sw]
                    first, second = [(a, b), (b, a)][fmt]
                    P.append(
                        f"Box {a} contains the {u}. Box {b} contains the {v}. Please {act} the contents of box {first} and box {second}. Question: What is in box {z}? Answer: The"
                    )
                    T.append([token(s) for s in ([v, u] if j ^ sw else [u, v])])
    X, t = ids(P)
    assert len(t.unique()) == 1
    return X, t, torch.tensor(T), t


def things(pairs, fmt):
    P = []
    T = []
    l = []
    for a, b in pairs:
        for u, v in [(a, b), (b, a)]:
            for mode in range(4):
                phrase = [
                    f"the {u} but ignored the {v}",
                    f"the {u} and collected the {v}",
                    f"the {u}. I ignored the {v}",
                    f"the {u}. I collected the {v}",
                ][mode]
                if fmt == 1:
                    phrase = phrase.replace("ignored", "left").replace(
                        "collected", "took"
                    )
                if mode == 1:
                    phrase = (
                        f"the {u} and the {v} together"
                        if fmt == 1
                        else f"the {u} and the {v} together"
                    )
                start = (
                    "I took "
                    if fmt == 1 and mode == 1
                    else ("I took " if fmt else "I collected ")
                ) + phrase
                l.append(len(enc(start)))
                P.append(
                    start
                    + [
                        ". I kept everything I collected. Later I sold",
                        ". Back home I carefully unpacked",
                    ][fmt]
                )
                T.append(
                    [token(w) for w in (["them", "it"] if mode % 2 else ["it", "them"])]
                )
    X, t = ids(P)
    return X, t, torch.tensor(T), torch.tensor(l)


if __name__ == "__main__":
    new = [w for w in load("../nouns") if w not in objects and one(w)]
    for task, items, fn in [("boxes", labels[288:], boxes), ("things", new, things)]:
        pairs = list(zip(items[::2], items[1::2]))[:64]
        test = pairs[16:]
        train = pairs[:16]
        m = Decoder(29052)
        lock = {}
        for i in range(2):
            p = fn(train, i)
            for site in ["query"] if task == "boxes" else ["assembly", "retrieval"]:
                z, s = run(m, p, site, fit=True)
                best = s.flatten().argsort(descending=True)[:4].tolist()
                ctrl = []
                for j in best:
                    ctrl.append(
                        next(
                            j // 12 * 12 + (j + d) % 12
                            for d in range(1, 12)
                            if j // 12 * 12 + (j + d) % 12 not in best + ctrl
                        )
                    )
                lock[str(i) + site] = [best, ctrl]
        write(task + "lock", dict(pairs=pairs, heads=lock))
        for step in [29052, 29042]:
            m = Decoder(step)
            out = {}
            for i in range(2):
                p = fn(test, i)
                z, _ = run(m, p, "base")
                row = dict(n=len(test), base=ci(z.mean(1)))
                for key, (j, c) in lock.items():
                    if key[0] != str(i):
                        continue
                    a, _ = run(m, p, key[1:], mask(j))
                    b, _ = run(m, p, key[1:], mask(c))
                    row[key] = dict(
                        patch=ci(a.mean(1)),
                        control=ci(b.mean(1)),
                        excess=ci((b - a).mean(1)),
                    )
                out[i] = row
                print(task, i, step, len(test), np.array(row["base"])[:, 0], flush=True)
            write(task + str(step), out)
