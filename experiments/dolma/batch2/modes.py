from base import *
from replay import Last

# Matched paired topics. Same final token and local scaffold in both senses.
topics = [
    ("a mortgage", "a canoe"),
    ("a loan", "a boat"),
    ("a credit card", "a waterfall"),
    ("a savings account", "a fishing rod"),
    ("a teller", "a sandbar"),
    ("a vault", "a marsh"),
    ("a checkbook", "a creek"),
    ("a cash deposit", "a flood"),
    ("a debit card", "a beach"),
    ("a dollar bill", "a fish"),
    ("a currency exchange", "a pond"),
    ("a financial adviser", "a stream"),
    ("a payment", "a bridge"),
    ("a cash machine", "a channel"),
    ("a banker", "a duck"),
    ("a balance sheet", "a lake"),
    ("an overdraft", "a heron"),
    ("a paycheck", "a beaver"),
    ("a wire transfer", "a kayak"),
    ("a safe deposit box", "a paddle"),
    ("an interest rate", "a rapid"),
    ("a bond", "a willow"),
    ("a pension fund", "a trout"),
    ("a banknote", "a wave"),
    ("a credit score", "a reed"),
    ("a tax refund", "a turtle"),
    ("a debt", "a sailboat"),
    ("a money order", "a swan"),
    ("a stock portfolio", "a dam"),
    ("a financial crisis", "a muddy slope"),
    ("an investment", "a streambed"),
    ("a transaction", "a sandbank"),
    ("a creditor", "a current"),
    ("an ATM", "an otter"),
    ("a withdrawal", "a ferry"),
    ("a coin", "a salmon"),
    ("a loan officer", "a crocodile"),
    ("a cheque", "an alligator"),
    ("a bank account", "a rowboat"),
    ("a security guard", "a kingfisher"),
]


def stimuli(train):
    pats = (
        [
            "I read about {} and the",
            "We discussed {} near the",
            "They mentioned {} at the",
        ]
        if train
        else [
            "The report mentioned {} and the",
            "She described {} close to the",
            "We heard about {} by the",
        ]
    )
    return [
        enc(p.format(t) + " bank")
        for pair in (topics[:16] if train else topics[16:])
        for p in pats
        for t in pair
    ]


def prepare(m, train):
    global last, lanes, hscales
    last = Last(m, stimuli(train))
    last.check()
    lanes = []
    hscales = []

    def capture(i, p):
        return p

    # Recover lanes using exact same-position residual before the product.
    for i in range(16):
        old = last.layers[i + 1][0] if i < 15 else last.out
        h = old - F.linear(last.act[:, i], m.layer(i, "ff_out"))
        hscales.append(rms(h))
        lanes.append(
            F.linear(h * rms(h) * m.layer(i, "ff_norm"), m.layer(i, "ff_proj")).chunk(
                2, 1
            )
        )


def profiles(i, u):
    chunks = []
    read = []
    for j in range(i):
        w = m.layer(j, "ff_out")
        pro = m.layer(i, "ff_proj") * m.layer(i, "ff_norm")
        # Dense-layer average absolute lane coupling, independent of input.
        for lane in range(2):
            mat = pro[lane * 1536 : (lane + 1) * 1536] @ w
            prod = last.act[:, j] * hscales[i]
            s = lanes[i][lane][:, u, None].sign()
            delta = prod * mat[u] * s
            mu = prod.abs() * mat.abs().mean(0)
            chunks.extend([(delta - mu).relu(), (-delta - mu).relu()])
    upstream = torch.cat(chunks, 1)
    for j in range(i + 1, 16):
        du, dg = (
            (m.layer(j, "ff_proj") * m.layer(j, "ff_norm")) @ m.layer(i, "ff_out")[:, u]
        ).chunk(2)
        up, g = lanes[j]
        read.append(
            (du * F.silu(g) + dg * up * g.sigmoid() * (1 + g * (1 - g.sigmoid())))
            * hscales[j]
            * last.act[:, i, u, None]
        )
    downstream = torch.cat(read, 1).abs()

    def sparse(x, k):
        val, idx = x.topk(k, 1)
        return torch.zeros_like(x).scatter_(1, idx, val)

    return sparse(upstream, 800), sparse(downstream, 1000)


def actual(i, u):
    def edit(j, p):
        if i == j:
            p[:, u] = 0
        return p

    _, p = last.run(torch.arange(last.n), edit, i)
    return (last.act[:, i + 1 :] - torch.stack(p[1:], 1)).flatten(1).abs()


def tf(x, idf=None):
    if idf is None:
        idf = ((1 + len(x)) / (1 + (x > 0).sum(0))).log()
    return F.normalize(x * idf), idf


def cluster(x):
    # Unsupervised two-way split initialized by first principal component.
    a = x - x.mean(0)
    y = torch.linalg.eigh(a @ a.T)[1][:, -1] > 0
    for _ in range(15):
        c = F.normalize(torch.stack([x[~y].mean(0), x[y].mean(0)]))
        y = (x @ c.T).argmax(1).bool()
    truth = torch.arange(len(x)) % 2 == 1
    if (y == truth).float().mean() < 0.5:
        y = ~y
    return y, float((y == truth).float().mean())


def fit(x, y):
    z, idf = tf(x)
    cent = F.normalize(torch.stack([z[~y].mean(0), z[y].mean(0)]))
    return idf, cent, F.normalize(z.mean(0), dim=0)


def score(x, ref):
    idf, c, pool = ref
    z, _ = tf(x, idf)
    s = z @ c.T
    truth = torch.arange(len(x)) % 2

    def stats(v):
        return ci(v.float().view(-1, 6).mean(1), 0.05 / 3)

    return dict(
        accuracy=stats(s.argmax(1) == truth),
        gain=stats(s[torch.arange(len(x)), truth] - z @ pool),
        gap=stats(s[torch.arange(len(x)), truth] - s[torch.arange(len(x)), 1 - truth]),
    )


m = Decoder(29052)
prepare(m, True)
bg = Last(m, fresh()[:256, :12].tolist()).act
candidates = []
for i in range(2, 13):
    a = last.act[:, i]
    sign = a.mean(0).sign()
    q = (a * sign).quantile(0.10, 0) / (bg[:, i] * sign).quantile(
        0.95, 0
    ).abs().clamp_min(0.01)
    for u in q.topk(2).indices.tolist():
        x, r = profiles(i, u)
        y, acc = cluster(tf(x)[0])
        candidates.append((acc, i, u, float(q[u]), int(sign[u])))
print(sorted(candidates, reverse=True), flush=True)
chosen = sorted([t for t in candidates if t[3] > 1], reverse=True)[:3]
refs = {}
for acc, i, u, q, s in chosen:
    x, r = profiles(i, u)
    y, _ = cluster(tf(x)[0])
    act = actual(i, u)
    refs[i, u] = [fit(z, y) for z in [x, r, act]]
write("mode_choices", dict(candidates=candidates, chosen=chosen, topics=topics))
for step in [29052, 29042]:
    m = Decoder(step)
    prepare(m, False)
    result = {}
    for acc, i, u, q, s in chosen:
        x, r = profiles(i, u)
        act = actual(i, u)
        out = {
            k: score(z, ref)
            for k, z, ref in zip(["up", "reader", "removal"], [x, r, act], refs[i, u])
        }
        out["same_sign"] = float((last.act[:, i, u] * s > 0).float().mean())
        out["reader_ids"] = [
            [divmod(j, 1536) for j in (row.topk(12).indices + (i + 1) * 1536).tolist()]
            for row in refs[i, u][1][1]
        ]
        result[f"{i}.{u}"] = out
        print(
            step,
            i,
            u,
            out["same_sign"],
            [out[k]["accuracy"] for k in ["up", "reader", "removal"]],
            flush=True,
        )
    write("modes" + str(step), result)
