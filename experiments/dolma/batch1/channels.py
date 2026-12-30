from common import *
from lexical import early
from collections import Counter

chan = [315, 14, 367, 65, 332, 248, 193, 131, 270]
for step in [29052, 29042]:
    m = Decoder(step)
    ids = fresh()[:128, :64]
    acts = []
    kls = []
    med = []
    for b in ids.split(16):
        a = []
        scale = []

        def hook(i, old, x, *args):
            global mid
            if i == 9:
                mid = x.clone()
            a.append(x[:, 0, chan])
            scale.append(x.abs().flatten(1).median(1).values)

        lp = m.logits(m(b, hook)[:, -1]).log_softmax(1)
        acts.append(torch.stack(a, 1))
        med.append(torch.stack(scale, 1))
        vals = []
        for j in chan + [0, 1, 2, 3, 4]:
            z = mid.clone()
            z[:, :, j] = 0
            q = m.logits(m(b, start=10, hidden=z)[:, -1]).log_softmax(1)
            vals.append((lp.exp() * (lp - q)).sum(1))
        kls.append(torch.stack(vals, 1))
    x = torch.cat(acts)
    kl = torch.cat(kls)
    rel = x.abs() / torch.cat(med)[:, :, None]
    ratio = x / x[:, :, :1]
    if step == 29052:
        ref = ratio[:, 9].median(0).values
    stable = (ratio[:, 6:14] / ref - 1).abs().amax(1) < 0.2
    ok = (
        (rel[:, 6:14] > 100).all(1)
        & stable
        & (x[:, 6:14].abs().amin(1) > x[:, [0, -1]].abs().amax(1))
    )
    result = {}
    for j, c in enumerate(chan):
        result[c] = dict(
            n=int(ok[:, j].sum()),
            stable_n=int(stable[:, j].sum()),
            by_block=(rel[:, :, j] > 100).sum(0).tolist(),
            raw=x[:, 9, j].median().item(),
            ratio=np.quantile(ratio[:, 9, j], [0.05, 0.5, 0.95]).tolist(),
            kl=ci(kl[:, j]),
            excess=ci(kl[:, j] - kl[:, -5:].mean(1), 0.05 / 9),
        )
        print(step, c, result[c]["n"], result[c]["excess"], flush=True)
    write("channels" + str(step), result)
    freq = Counter(panel()[32:288].flatten().tolist())
    res = {}
    for w, u, sign, _ in json.loads((D / "word_choices.json").read_text()):
        v = max((i for i in freq if vocab[i].strip().lower() == w), key=freq.get)
        c = min(
            (i for i in freq if vocab[i].strip().lower() != w),
            key=lambda i: abs(freq[i] - freq[v]),
        )
        b = fresh()[256:384, :24].repeat(2, 1)
        b[:128, -1] = v
        b[128:, -1] = c

        def act(q):
            it = early(m, q)
            return next(p for i, p in it if i == u // 1536)[:, -1, u % 1536]

        z = torch.cat([act(q) for q in b.split(16)])
        d = sign * (z[:128] - z[128:])
        res[w] = dict(
            target=vocab[v],
            control=vocab[c],
            counts=[freq[v], freq[c]],
            wins=int((d > 0).sum()),
            effect=ci(d, 0.005),
        )
    write("frequency" + str(step), res)
