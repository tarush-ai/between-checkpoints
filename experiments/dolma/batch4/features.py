from dev import *

codes = np.array([[-1, 1, -1, 1], [-1, -1, 1, 1], [1, -1, -1, 1]])


def experiment(m, repair=False):
    hosts = torch.tensor(np.load(D / "fresh.npy")[128:, :8], dtype=torch.long)
    nouns = words[48:96] if repair else words[:48]
    sets = torch.tensor([token(w) for w in nouns]).view(12, 4)
    ids = []
    for a, b, c, d in sets:
        ids.append(
            torch.cat(
                [
                    hosts.repeat_interleave(4, 0),
                    torch.tensor([[a, c], [a, d], [b, c], [b, d]]).repeat(128, 1),
                ],
                1,
            )
        )

    def get(x):
        res = []
        m(
            x,
            lambda i, o, y, *rest: res.append(y[:, -1].clone())
            if i == (15 if repair else 8)
            else None,
        )
        return res[0]

    x = (
        torch.cat([get(b) for b in torch.cat(ids).split(128)])
        .view(12, 128, 4, 384)
        .numpy()
    )
    x = x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)

    def contrasts(x):
        return np.einsum("ahcd,fc->afhd", x, codes).reshape(36, -1, 384) / 4

    def norm(a):
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-10)

    tr = x[:, :48]
    te = x[:, 48:]
    U = norm(contrasts(tr).mean(1))
    V = norm(contrasts(te).mean(1))
    sim = U @ V.T

    def accuracy(U):
        a = np.einsum(
            "ahcd,afd->afhc",
            te - tr.mean((1, 2))[:, None, None, :],
            U.reshape(12, 3, 384),
        )
        return ((a * codes[None, :, None, :]) > 0).mean(-1).reshape(36, 80)

    null = norm(
        (contrasts(tr) * np.random.default_rng(44).choice([-1, 1], (36, 48, 1))).mean(1)
    )
    acc = accuracy(U)
    shuffle = accuracy(null)
    return dict(
        acc=acc,
        shuffle=shuffle,
        identity=sim.argmax(1),
        signal=np.linalg.norm(contrasts(tr).mean(1), axis=1),
        diagonal=sim.diagonal(),
        directions=U,
    )


if __name__ == "__main__":
    for step in grid:
        while not (cache / steps[step]["revision"] / "model.safetensors").exists():
            time.sleep(15)
        m = Decoder(step)
        for repair in (False, True):
            dest = D / f"features{int(repair)}_{step}.npz"
            if replay_all or not dest.exists():
                np.savez_compressed(dest, **experiment(m, repair))
        print(step, flush=True)
