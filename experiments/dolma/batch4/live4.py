from dev import *


def primary(s):
    m = Decoder(s)
    X, t = ids(
        [
            f"The {w}{u} {prep} the {d}"
            for w in words[48:176]
            for prep in ["opposite", "alongside"]
            for d in ["wall", "walls"]
            for u in ["", "s"]
        ]
    )
    order = read("state" + str(s))["agree"]["order"]
    rows = []
    for b in X.split(128):
        ix = torch.arange(len(b)) ^ 1

        def margin(y):
            return y * rms(y) @ output(m) * torch.tensor([1.0, -1.0]).repeat(64)

        v = []

        def run(j):
            def hook(i, o, y, p, A, q, k, h, V):
                if j == None:
                    v.append(V[:, -1].clone())
                elif j // 12 == i:
                    u = slice(j % 12 * 32, j % 12 * 32 + 32)
                    y[:, -1] = mlp(
                        m,
                        i,
                        h[:, -1]
                        + F.linear(
                            V[ix, -1, u] - V[:, -1, u], m.layer(i, "attn_out")[:, u]
                        ),
                    )

            return margin(m(b, hook)[:, -1])

        z = run(None)
        x = m.w["wte.weight"][b[:, -1]]
        for i in range(16):
            a = v[i].view(len(b), 12, 32).clone()
            for j in order[:3]:
                if j // 12 == i:
                    a[:, j % 12] = a[ix, j % 12]
            x = mlp(m, i, x + F.linear(a.flatten(1), m.layer(i, "attn_out")))
        row = [group((margin(x) + z[ix]).abs()), group((z + z[ix]).abs())]
        if s in [3750, 6250, 7500, 8750, 11250, 12500, 29042, 29052]:
            row.extend([group(z - run(j)) for j in [151, 186]])
        rows.append(torch.stack(row, 1))
    return torch.cat(rows).numpy()


if __name__ == "__main__":
    result = {}
    live = {}
    for s in grid:
        a = primary(s)
        result[s] = dict(
            error=a[:, 0].mean() / a[:, 1].mean(),
            bound=ci(a[:, 0] - 0.2 * a[:, 1], 0.05 / 26),
        )
        if a.shape[1] == 4:
            live[s] = a[:, 2:]
        print(s, result[s], flush=True)
    write("three", result)
    write(
        "live4",
        dict(
            cost={s: ci(q) for s, q in live.items()},
            diff={
                f"{i}-{j}": ci(live[j] - live[i], 0.05 / 56)
                for i in live
                for j in live
                if i < j
            },
        ),
    )
