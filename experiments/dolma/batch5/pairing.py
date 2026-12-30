"""Selection-aware null: re-rank top 16 on discovery for each permuted writer assignment."""

from dynamics import *


def paired(st):
    m = Decoder(st)
    X = torch.tensor(np.load("panel.npy")[:72], dtype=torch.long)
    out = []

    def hook(i, o, x, p, A, q, k, h, v):
        W = m.layer(i, "ff_out").T
        U, G = (m.layer(i, "ff_proj") * m.layer(i, "ff_norm")).chunk(2)
        H = h.flatten(0, 1)
        r = rms(H)
        z = H * r
        u, g = F.linear(z, torch.cat([U, G])).chunk(2, -1)
        c = r * F.silu(g)
        b = r * u * g.sigmoid() * (1 + g * (1 - g.sigmoid()))

        def jac(s):
            return (
                c[s].mean(0)[:, None] * U
                + b[s].mean(0)[:, None] * G
                - ((c[s] * u[s] + b[s] * g[s]).T @ z[s]) / (384 * len(z[s]))
            )

        train = jac(slice(0, 512))
        test = jac(slice(512, None))
        # full matrix of inner products, exact recipient norms
        L = train @ unit(W).T * W.norm(dim=1)[:, None]
        M = test @ unit(W).T * W.norm(dim=1)[:, None]
        core = L.diag().abs().topk(16).indices
        check = torch.tensor(np.load(f"t{st}.npz")["core"][i])
        assert set(check.tolist()) == set(core.tolist())
        perms = torch.arange(1536).repeat(2049, 1)
        order = W.norm(dim=1).argsort().reshape(48, 32)
        offset = torch.randint(1, 32, (2048, 48, 1))
        perms[1:, order.flatten()] = order[
            torch.arange(48)[None, :, None], (torch.arange(32) + offset) % 32
        ].flatten(1)

        def statistic(a, b):
            score = a[torch.arange(1536), perms]
            ids5 = score.abs().topk(16, 1).indices
            return (score.gather(1, ids5).sign() * b[ids5, perms.gather(1, ids5)]).mean(
                1
            )

        raw = statistic(L, M)
        norm = statistic(L / W.norm(dim=1)[:, None], M / W.norm(dim=1)[:, None])
        out.append(
            [
                [a[0].item(), a[1:].mean().item(), (a >= a[0]).float().mean().item()]
                for a in [raw, norm]
            ]
        )

    m(X, hook)
    return out


if __name__ == "__main__":
    torch.manual_seed(520)
    res = {}
    for st in [0, 1250, 2500, 3750, 29042, 29052]:
        res[st] = paired(st)
        save("pairing", res)
        print(st, flush=True)
