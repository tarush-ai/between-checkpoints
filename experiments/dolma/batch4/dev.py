import os

replay_all = os.environ.get("BATCH4_REPLAY") == "1"
from base import *
import time

words = [
    w for w in load("../nouns") if one(w) and one(w + "s") and w not in ["wall", "gate"]
]
np.random.default_rng(412).shuffle(words)
grid = list(map(int, (HERE / "matrix.csv").read_text().splitlines()[0].split(",")[1:]))


def output(m):
    return (
        m.w["ff_out.weight"][token("is")] - m.w["ff_out.weight"][token("are")]
    ) * m.w["ln_f.weight"]


def agreement(m):
    prompts = [
        f"The {w}{s} {prep} the {d}"
        for j, w in enumerate(words[:176])
        for prep in (["beyond", "below"] if j < 48 else ["opposite", "alongside"])
        for d in ["wall", "walls"]
        for s in ["", "s"]
    ]
    X, t = ids(prompts)
    assert t.unique().numel() == 1
    v = []
    z = []
    for b in X.split(128):
        a = []
        y = m(b, lambda i, o, x, p, A, q, k, h, V: a.append(V[:, -1].clone()))[:, -1]
        z.append(y * rms(y))
        v.append(torch.stack(a, 1))
    z = torch.cat(z)
    v = torch.cat(v)
    start = m.w["wte.weight"][X[:, -1]]
    sign = torch.tensor([1.0, -1.0]).repeat(len(X) // 2)
    direction = output(m)

    def replay(a, x):
        for i in range(16):
            x = mlp(m, i, x + F.linear(a[:, i], m.layer(i, "attn_out")))
        return (x * rms(x)) @ direction

    torch.testing.assert_close(replay(v, start), z @ direction, atol=0.0002, rtol=0.001)
    n = 48 * 8
    with torch.enable_grad():
        a = v[:n].clone().requires_grad_()
        (replay(a, start[:n]) * sign[:n]).sum().backward()
        score = ((a - a[torch.arange(n) ^ 1]) * a.grad).view(n, 192, 32).sum(-1).mean(0)
    order = score.argsort(descending=True)
    test = z[n:]
    v = v[n:]
    start = start[n:]
    s = sign[n:]
    clean = (test @ direction) * s
    other = torch.arange(len(v)) ^ 1
    full = -clean[other]

    def swap(H):
        b = v.clone().view(len(v), 192, 32)
        b[:, H] = b[other][:, H]
        return replay(b.flatten(1).view_as(v), start) * s

    curves = []
    for rank in [order, order.flip(0)]:
        curves.append([group((swap(rank[:k]) - full).abs()) for k in sizes])
    heads = {
        str(j): group(clean - swap([j]))
        for j in set(winners + [151, 186, int(order[0])])
    }
    train = z[:n]
    labels = sign[:n]

    def reader(l):
        a = train.T @ l
        return a / a.norm()

    return dict(
        order=order,
        base=clean,
        den=group((clean - full).abs()),
        curves=curves,
        heads=heads,
    ), dict(
        test=test.numpy(),
        train=train.numpy(),
        native=direction.numpy(),
        refit=reader(labels).numpy(),
        shuffle=reader(labels[torch.randperm(n)]).numpy(),
    )


sizes = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192]


def induction(m):
    rng = np.random.default_rng(4851)
    a = torch.tensor(
        np.stack(
            [rng.choice(np.arange(2, 50254), 25, replace=False) for _ in range(192)]
        )
    )
    b = a[:, :12]
    sh = torch.roll(b, 3, 1)
    x = torch.cat(
        [torch.full((384, 1), 50279), a[:, :24].repeat(2, 1), torch.cat([b, sh])], 1
    )
    d = (m.w["ff_out.weight"][a[:, 12]] - m.w["ff_out.weight"][a[:, 24]]) * m.w[
        "ln_f.weight"
    ]

    def diff(v):
        return v[:192] - v[192:]

    def run(x, d, j=None):
        att = []
        direct = []

        def hook(i, o, y, p, A, q, k, h, V):
            w = m.layer(i, "attn_out")
            if j is None:
                att.append(A[:, :, -1, 13])
                direct.append(((d @ w) * V[:, -1]).view(len(x), 12, 32).sum(2))
            elif j // 12 == i:
                u = slice(j % 12 * 32, j % 12 * 32 + 32)
                y[:, -1] = mlp(m, i, h[:, -1] - F.linear(V[:, -1, u], w[:, u]))

        y = m(x, hook)[:, -1]
        if j is None:
            return (
                diff((y * d * rms(y)).sum(1)),
                diff(torch.cat(att, 1)),
                diff(torch.cat(direct, 1) * rms(y)),
            )
        return diff((y * d * rms(y)).sum(1))

    base, att, dr = run(x, d.repeat(2, 1))
    win = int(dr[:64].mean(0).argmax())
    out = {}
    for j in set([101, 83, win]):
        c = j // 12 * 12 + (j + 1) % 12
        cost = base - run(x, d.repeat(2, 1), j)
        ctrl = base - run(x, d.repeat(2, 1), c)
        out[j] = ci(torch.stack([att[:, j], cost, ctrl, cost - ctrl], 1)[64:], 0.05 / 3)
    return dict(win=win, base=ci(base[64:]), heads=out)


def natural(m):
    out = []
    for a in torch.tensor(np.load(D / "fresh.npy")[:128], dtype=torch.long).split(4):
        ix = torch.cat([torch.arange(41, 57), torch.arange(491, 507)])
        y = m(a)[:, ix - 1]
        loss = F.cross_entropy(
            m.logits(y).flatten(0, 1), a[:, ix].flatten(), reduction="none"
        ).reshape(len(a), 2, 16)
        out.append(loss[:, 0] - loss[:, 1])
    return torch.cat(out).numpy()


if __name__ == "__main__":
    winners = []
    for step in grid:
        tag = "state" + str(step)
        if not replay_all and (D / (tag + ".json")).exists():
            winners.append(read(tag)["agree"]["order"][0])
            continue
        while not (cache / steps[step]["revision"] / "model.safetensors").exists():
            time.sleep(10)
        torch.manual_seed(41)
        m = Decoder(step)
        print(time.ctime(), step, flush=True)
        ag, raw = agreement(m)
        winners.append(ag["order"][0].item())
        print("agreement", winners[-1], flush=True)
        ind = induction(m)
        print("induction", ind["win"], flush=True)
        loss = natural(m)
        np.savez_compressed(D / (tag + ".npz"), loss=loss, **raw)
        write(tag, dict(agree=ag, ind=ind, loss=ci(loss.mean(1)), point=ci(loss[:, 8])))
