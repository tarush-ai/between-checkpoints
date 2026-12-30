from common import *

pool = [
    s.strip()
    for s in vocab
    if s.startswith(" ")
    and s[1:].isalpha()
    and s[1:].isascii()
    and s.islower()
    and len(s) > 3
    and one(s.title().strip())
    and one(s.strip())
]
rng = np.random.default_rng(614)
rng.shuffle(pool)
lists = np.array(pool[:2400]).reshape(-1, 3)


def target(row, j):
    s = row[0 if j % 2 == 0 else -1]
    return s.title() if j >= 2 else s


def fmt(row, style):
    return [
        "Input: " + ", ".join(row) + "\nOutput:",
        " " + " ".join(row) + " ->",
        " [" + ", ".join(row) + "] =",
    ][style]


def prompts(start, n, j, style=0, mode=0):
    P = []
    T = []
    for i, row in enumerate(lists[start : start + n]):
        demo = lists[(np.arange(6) + i * 6) % 144]
        prefix = (
            ""
            if mode == 0
            else "".join(
                fmt(r, style) + " " + target(demo[(k + (mode == 2)) % 6], j) + "\n"
                for k, r in enumerate(demo)
            )
        )
        P.append(prefix + fmt(row, style))
        T.append(token(target(row, j)))
    return P, torch.tensor(T)


def get(m, p, trace=False):
    out = []
    head = []
    for i in range(0, len(p), 24):
        x, t = ids(p[i : i + 24])
        a = []

        def hook(l, o, y, b, A, q, k, h, v):
            a.append(v[torch.arange(len(t)), t])

        out.append(m.logits(m(x, hook)[torch.arange(len(t)), t]))
        head.append(torch.stack(a, 1))
    return torch.cat(out), torch.cat(head)


def extract(m, j, style):
    p, t = prompts(144, 48, j, style, 1)
    l, h = get(m, p)
    q, _ = prompts(144, 48, j, style, 2)
    w, b = get(m, q)

    def writes(h):
        return torch.stack(
            [
                (
                    v.view(12, 32)[:, None, :]
                    * m.layer(i, "attn_out").view(384, 12, 32).permute(1, 0, 2)
                ).sum(-1)
                for i, v in enumerate(h.mean(0))
            ]
        ).flatten(0, 1)

    return writes(h), writes(b), [int((z.argmax(1) == t).sum()) for z in [l, w]]


def evaluate(m, P, T, i, vec):
    x, t = ids(P)
    r = torch.arange(len(t))

    def hook(k, o, y, *args):
        if k == i:
            y[r, t] += vec

    l = m.logits(m(x, hook)[r, t])
    return torch.stack([(l.argmax(1) == T).float(), l.log_softmax(1)[r, T]], 1)


def screen(m, j, style):
    H, B, qual = extract(m, j, style)
    P, T = prompts(192, 32, j, style)
    x, t = ids(P)
    r = torch.arange(len(t))
    acts = []
    with torch.enable_grad():

        def hook(k, o, y, *args):
            y.requires_grad_()
            acts.append(y)

        l = m.logits(m(x, hook)[r, t]).log_softmax(1)[r, T]
        g = torch.stack([a[r, t].mean(0) for a in torch.autograd.grad(l.mean(), acts)])
    trials = []
    for i in [2, 5, 8, 11, 14]:
        for kind, v in enumerate([H, H - B]):
            rank = (v @ g[i]).argsort(descending=True)
            for k in [5, 20, 60]:
                a = rank[:k]
                d = v[a].sum(0)
                for scale in [1, 3]:
                    z = evaluate(m, P, T, i, d * scale).mean(0)
                    trials.append([*z.tolist(), i, kind, a.tolist(), scale])
    return qual, sorted(trials, reverse=True)


if __name__ == "__main__":
    m = Decoder(29052)
    for j in range(4):
        for style in range(3):
            h, b, q = extract(m, j, style)
            print(j, style, q, flush=True)
