from routes import *
from dynamics import interval

splitframes = ["The {} outside the small {}", "The {} underneath the {}"]


def split(m, frozen=None):
    a = [w for w in load("../nouns") if w not in ["barn", "pole", "bench", "horse"]]
    np.random.default_rng(560).shuffle(a)
    words5 = a[:32] + [w for w in a[240:] if w not in ["house", "box"]][:32]
    assert len(words5) == 64
    prompts = [
        splitframes[j >= 32].format(w + s, ("house" if j < 32 else "box") + b)
        for j, w in enumerate(words5)
        for b in ["", "s"]
        for s in ["", "s"]
    ]
    l = Live(m, list(map(enc, prompts)))
    y = torch.tensor([1.0, -1.0]).repeat(128)
    states = l.states()[[14, 16]]
    d = (m.w["ff_out.weight"][token("is")] - m.w["ff_out.weight"][token("are")]) * m.w[
        "ln_f.weight"
    ]

    def fit(h):
        return unit(y[:128] @ h[:, :128])

    reader = fit(states)
    # Fit residual reader on the second distractor stratum; pooled training
    # mean difference is zero in the orthogonal complement by construction.
    residual = (
        states - (states * reader[:, None]).sum(-1, keepdim=True) * reader[:, None]
    )
    second = unit(
        y[:128].reshape(-1, 4)[:, 2:].flatten()
        @ residual[:, :128].reshape(2, 32, 4, 384)[:, :, 2:].flatten(1, 2)
    )
    dirs = torch.stack([reader, second])
    if frozen is None:
        return dirs
    dirs = torch.cat([dirs, frozen])
    score = torch.einsum("lnh,klh->kln", states, dirs)
    acc = ((score - score[:, :, :128].mean(2, keepdim=True)) * y > 0).float()

    def group5(x):
        return x[..., 128:].reshape(*x.shape[:-1], 32, 4).mean(-1)

    costs = []
    for j, i in enumerate([13, 15]):
        h = states[j]
        v = dirs[:, j, None]
        e = v * ((h[torch.arange(256) ^ 1] - h) * v).sum(-1, keepdim=True)
        z = l.run5(i + 1, (h + torch.cat([e, e.roll(31, -1)])).flatten(0, 1)).view(
            8, 256, 384
        )
        gap = (z * rms(z) @ d) * y
        costs.append(group5(gap[4:] - gap[:4]))
    return (
        group5(acc),
        torch.stack(costs, 1),
        group5(((l.out * rms(l.out) @ d) * y > 0).float()),
    )


if __name__ == "__main__":
    fixed = split(Decoder(29052))
    out = {}
    for st in sorted(steps):
        x, c, g = split(Decoder(st), fixed)
        row = dict(
            accuracy=ci(x.permute(2, 0, 1)), causal=ci(c.permute(2, 0, 1)), native=ci(g)
        )
        if st:
            row.update(
                change=interval((x - prev).permute(2, 0, 1), 200),
                costChange=interval((c - pc).permute(2, 0, 1), 200),
            )
        out[st] = row
        prev = x
        pc = c
        save("split", out)
        print(st, flush=True)
