from tasks5 import *

layers = [0, 4, 8, 12, 15]


def lexical(m, r):
    X = torch.tensor(
        np.load("panel.npy")[128 + 768 * r : 896 + 768 * r], dtype=torch.long
    )
    rng = torch.Generator(device="cpu").manual_seed(515)
    idx = torch.randperm(1536, generator=rng, device="cpu")[:256].to(device)
    R = unit(torch.randn(256, 1536, generator=rng, device="cpu")).to(device)
    acts = {i: [] for i in layers}

    def tap(i, o, z, p, *args):
        if i in acts:
            acts[i].append(torch.cat([p.index_select(-1, idx), p @ R.T], -1))

    for b in X.split(48):
        m(b, tap)
    T = X[384:].flatten()
    freq = torch.bincount(T, minlength=50304) / len(T)
    out = {}
    for i in layers:
        A = torch.cat(acts[i])
        a = A[:384].double()
        b = A[384:]

        def kurt(x):
            z = x - x.mean((0, 1))
            return z.pow(4).mean((0, 1)) / z.square().mean((0, 1)).square() - 3

        drop = (a - a.mean((0, 1))).abs().amax(1).argmax(0)
        keep = torch.arange(384)[:, None] != drop
        reduced = a.permute(2, 0, 1)[keep.T].reshape(512, 383, 64).permute(1, 2, 0)
        out[f"k{i}"] = torch.stack([kurt(a), kurt(reduced)])
        for sign in [-1, 1]:
            v = b * sign
            val, j = v.max(1)
            ix = val.topk(21, 0).indices
            unique = ix * 64 + j.gather(0, ix)
            ids5 = T[
                torch.stack(
                    [v.flatten(0, 1).topk(20, 0).indices, unique[:20], unique[1:]]
                )
            ]
            cnt = (ids5[:, :, None, :] == ids5[:, None, :, :]).sum(2)
            peak, which = cnt.max(1)
            winner = ids5.gather(1, which[:, None, :]).squeeze(1)
            out[f"s{i}_{sign}"] = torch.stack([peak / 20, freq[winner], winner.float()])
    np.savez_compressed(
        f"lex{sys.argv[1]}_{r}",
        idx=idx.cpu().numpy(),
        **{k: v.cpu().numpy() for k, v in out.items()},
    )


if __name__ == "__main__":
    m = Decoder(int(sys.argv[1]))
    for r in [0, 1]:
        lexical(m, r)
