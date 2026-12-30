from reference import *


# Masculine titles, same label repeated for one individual. Explicit instruction
# fixes intended scope. One-token titles and names, equal final distances.
def make(pairs, f):
    P = []
    T = []
    L = []
    for a, b in pairs:
        for u, v in [(a, b), (b, a)]:
            for j in range(4):
                who = u if j % 2 else v
                s = [
                    f"Mr {who} arrived before Mr {v}",
                    f"Mr {who} and Mr {v} arrived",
                    f"Mr {who} arrived. Mr {v} arrived",
                    f"Mr {who} arrived. Mr {v} arrived",
                ][j]
                if j == 0:
                    s = f"Mr {v} arrived by himself"
                lead = "Describe everyone who arrived. "
                s = lead + s
                L.append(len(enc(s)))
                P.append(
                    s
                    + [
                        ". After signing in,",
                        ". A minute later,",
                        ". Once inside,",
                        ". At the door,",
                        ". When asked for identification,",
                        ". As expected,",
                    ][f]
                )
                T.append(
                    [token(t) for t in (["they", "he"] if j % 2 else ["he", "they"])]
                )
    X, t = ids(P)
    return X, t, torch.tensor(T), torch.tensor(L)


if __name__ == "__main__":
    pairs = list(zip(labels[460:620:2], labels[461:620:2]))
    tr = pairs[:16]
    te = pairs[16:]
    m = Decoder(29052)
    scores = []
    for f in range(6):
        z, _ = run(m, make(tr, f), "base")
        scores.append(z.mean((0, 1)).tolist())
    f = int(np.min(scores, 1).argmax())
    lock = {}
    for site in ["assembly", "retrieval"]:
        _, s = run(m, make(tr, f), site, fit=True)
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
        lock[site] = [best, ctrl]
    write("peopleLock", dict(pairs=pairs, scores=scores, choice=f, heads=lock))
    for step in [29052, 29042]:
        m = Decoder(step)
        p = make(te, f)
        z, _ = run(m, p, "base")
        row = dict(n=len(te), base=ci(z.mean(1)))
        for key, (j, c) in lock.items():
            a, _ = run(m, p, key, mask(j))
            b, _ = run(m, p, key, mask(c))
            row[key] = dict(
                patch=ci(a.mean(1)), control=ci(b.mean(1)), excess=ci((b - a).mean(1))
            )
        write("people" + str(step), row)
