from vector import *


def vectors(m):
    return [extract(m, j, 0)[:2] for j in range(3)]


def make(pair, row):
    _, _, i, kind, idx, scale = row
    h, b = pair
    return [(h - kind * b)[idx].sum(0) * scale, (b - kind * h)[idx].sum(0) * scale]


def match(v, d):
    return F.normalize(d, dim=0) * v.norm()


def pick(m, V):
    trials = []
    for i in [2, 5, 8, 11, 14]:
        rows = []
        for j in range(3):
            P, T = prompts(224, 32, j)
            base = evaluate(m, P, T, i, 0)[:, 0].mean()
            tests = []
            for row in [r for r in load(f"fv_0_{j}")[1] if r[2] == i][:4]:
                v, s = make(V[j], row)
                good, shuf = [
                    evaluate(m, P, T, i, d)[:, 0].mean().item() for d in [v, s]
                ]
                tests.append([good - max(float(base), shuf), good, row])
            rows.append(max(tests))
        trials.append([min(r[0] for r in rows), sum(r[0] for r in rows), i, rows])
    print([(v, w, i) for v, w, i, _ in trials], flush=True)
    write("transfer_lock", trials)
    return max(trials)


def test(m, V, choice, j, start, n):
    _, _, i, rows = choice
    v, s = make(V[j], rows[j][2])
    wrong = make(V[(j + 1) % 3], rows[(j + 1) % 3][2])[0]
    p, t = prompts(start, n, j)
    a, b = [
        (get(m, prompts(start, n, j, 0, k)[0])[0].argmax(1) == t).float()
        for k in [1, 2]
    ]
    controls = [0, s, match(v, wrong), v.roll(77)]
    z = [evaluate(m, p, t, i, d)[:, 0] for d in [v] + controls]
    # same selected heads using wrong task demonstrations
    w = make(V[(j + 1) % 3], rows[j][2])[0]
    same = evaluate(m, p, t, i, match(v, w))[:, 0]
    return torch.stack(
        [a, b, a - b, *z, *[z[0] - q for q in z[1:]], same, z[0] - same], 1
    )


if __name__ == "__main__":
    for step in [29052, 29042]:
        m = Decoder(step)
        V = vectors(m)
        if step == 29052:
            choice = pick(m, V)
        data = []
        for j in range(3):
            z = test(m, V, choice, j, 256, 128)
            print(step, j, choice[2], z.mean(0), flush=True)
            data.append(dict(ci=stats(z), raw=z.tolist()))
        write("transfer" + str(step), data)
