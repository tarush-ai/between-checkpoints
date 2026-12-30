from dev import *


# Minimal rerun of only the missing single-head comparisons.
def fill(step, top):
    tag = "cross" + str(step)
    a = read("state" + str(step))["agree"]
    prior = (
        read(tag) if not replay_all and (D / (tag + ".json")).exists() else a["heads"]
    )
    missing = set(top) - set(map(int, prior))
    if missing:
        m = Decoder(step)
        prompts = [
            f"The {w}{s} {prep} the {d}"
            for w in words[48:176]
            for prep in ["opposite", "alongside"]
            for d in ["wall", "walls"]
            for s in ["", "s"]
        ]
        X, t = ids(prompts)
        costs = {j: [] for j in missing}
        for q, b in enumerate(X.split(128)):
            v = []
            y = m(b, lambda i, o, x, p, A, Q, k, h, V: v.append(V[:, -1].clone()))[
                :, -1
            ]
            clean = (y * rms(y) @ output(m)) * torch.tensor([1.0, -1.0]).repeat(64)
            torch.testing.assert_close(
                clean,
                torch.tensor(a["base"][q * 128 : (q + 1) * 128]),
                atol=0.0002,
                rtol=0.001,
            )
            for j in missing:
                x = m.w["wte.weight"][b[:, -1]]
                for i in range(16):
                    h = v[i].clone()
                    if i == j // 12:
                        u = slice(j % 12 * 32, j % 12 * 32 + 32)
                        h[:, u] = v[i][torch.arange(128) ^ 1, u]
                    x = mlp(m, i, x + F.linear(h, m.layer(i, "attn_out")))
                costs[j].append(
                    group(
                        clean
                        - (x * rms(x) @ output(m))
                        * torch.tensor([1.0, -1.0]).repeat(64)
                    )
                )
        prior.update({str(k): torch.cat(c) for k, c in costs.items()})
    write(tag, prior)
