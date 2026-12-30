from base import *
from fetch import names
import copy

torch.manual_seed(239)
q, r = torch.linalg.qr(torch.randn(10, 384, 384, dtype=torch.float64))
q = q * r.diagonal(dim1=1, dim2=2).sign()[:, None, :]


def verify(m):
    b = fresh()[:3, :16]
    a = m.logits(m(b))
    errors = []
    for Q in q.float():
        z = copy.copy(m)
        z.w = m.w.copy()
        for k, w in m.w.items():
            if k == "wte.weight":
                z.w[k] = w @ Q
            elif k.endswith("norm.weight") or k == "ln_f.weight":
                z.w[k] = torch.ones_like(w)
            elif k.endswith("_out.weight") and "blocks" in k:
                z.w[k] = Q.T @ w
            else:
                gain = (
                    "ln_f.weight"
                    if k == "ff_out.weight"
                    else k.replace("_proj", "_norm").replace("att_norm", "attn_norm")
                )
                z.w[k] = (w * m.w[gain]) @ Q
        y = z.logits(z(b))
        errors.append(float((y - a).abs().max()))
        torch.testing.assert_close(y, a, atol=0.003, rtol=0.0003)
    return errors


def extract(m, items):
    ids = [enc(s.rstrip(".!? ")) for s in items]
    out = torch.empty(len(ids), 16, 384)
    for indices in torch.tensor(
        sorted(range(len(ids)), key=lambda i: len(ids[i]))
    ).split(48):
        x = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(ids[i]) for i in indices], batch_first=True, padding_value=0
        )
        mask = (
            torch.arange(x.size(1))[None, :]
            < torch.tensor([len(ids[i]) for i in indices])[:, None]
        )
        mask[:, 0] = False

        def obs(i, old, z, *args):
            out[indices, i] = (z * mask[:, :, None]).sum(1) / mask.sum(1, True)

        m(x, obs)
    return out.transpose(0, 1)


def corr(a):
    x = a - a.mean(1, True)
    y = torch.tensor([1.0, -1.0]).repeat(a.size(1) // 2)
    return (x * y[None, :, None]).sum(1) / x.norm(dim=1).clamp_min(1e-10) / y.norm()


def inputs(name):
    rng = np.random.default_rng(212)
    if name == "perceptual":
        rows = list(csv.reader(open("inputs/perceptual.csv")))[1:]
        rng.shuffle(rows)
        rows = rows[:8000]
        return [r[0].lower() for r in rows], torch.tensor(
            [list(map(float, r[1:7])) for r in rows]
        )
    pairs = {}
    for line in open("inputs/" + name + "_pairs.jsonl"):
        r = json.loads(line)
        g, b = r["sentence_good"], r["sentence_bad"]
        if g != b:
            pairs.setdefault(g, b)
    a = list(pairs.items())
    rng.shuffle(a)
    return [
        ("Consider " + w if name == "hypernymy" else w) for pair in a for w in pair
    ], torch.tensor([1.0, -1.0]).repeat(len(a), 1).view(-1, 1)


def words(m, items):
    pre = enc("The meaning of the word '")
    result = []
    for i in range(0, len(items), 64):
        ids = [pre + enc(w) for w in items[i : i + 64]]
        x = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(a) for a in ids], batch_first=True
        )
        mask = (torch.arange(x.size(1)) >= len(pre)) & (
            torch.arange(x.size(1))[None, :]
            < torch.tensor(list(map(len, ids)))[:, None]
        )
        a = []

        def obs(j, old, z, *args):
            a.append((z * mask[:, :, None]).sum(1) / mask.sum(1, True))

        m(x, obs)
        result.append(torch.stack(a))
    return torch.cat(result, 1)


def std(x):
    return (x - x.mean(1, True)) / x.std(1, unbiased=False, keepdim=True).clamp_min(
        1e-8
    )


for name in ["hypernymy", "wug", "perceptual"]:
    items, y = inputs(name)
    n = int(len(y) * 0.6) // 2 * 2
    extractor = words if name == "perceptual" else extract
    for step in [29052, 29042]:
        m = Decoder(step)
        if step == 29052:
            x = extractor(m, items[:n])
            x -= x.mean(1, True)
            Y = std(y[:n][None])
            C = x.transpose(1, 2) @ x
            T = x.transpose(1, 2) @ Y
            fit = F.normalize(
                torch.linalg.solve(
                    C
                    + 0.001
                    * C.diagonal(dim1=1, dim2=2).mean(1)[:, None, None]
                    * torch.eye(384),
                    T,
                ),
                dim=1,
            )
            choices = []
            axes = []
            for Q in [torch.eye(384)] + list(q.float()):
                r = (Q.T @ T) / (Q.T @ C @ Q).diagonal(dim1=1, dim2=2).clamp_min(
                    1e-10
                ).sqrt()[:, :, None]
                j = r.abs().argmax(1)
                s = r.gather(1, j[:, None, :]).sign()
                choices.append(Q.T[j].transpose(1, 2) * s)
                axes.append(j.tolist())
            write(name + "_axes", axes)
        test = extractor(m, items[n:])
        target = std(y[n:][None])

        def influence(mat):
            z = std(test @ mat)
            corr = (z * target).mean(1, True)
            v = z * target - corr * (z.square() + target.square()) / 2 + corr
            return v.mean(0).mean(1), corr[:, 0]

        a, c = influence(choices[0])
        b = torch.stack([influence(M)[0] for M in choices[1:]]).mean(0)
        d, _ = influence(fit)
        z = torch.stack([a, b, d, a - b, d - a], 1)
        if name != "perceptual":
            z = z.reshape(-1, 2, 5).mean(1)
        r = dict(n=len(z), summary=ci(z, 0.05 / 3), native_by_layer=c.tolist())
        print(name, step, r["summary"], flush=True)
        write(name + str(step), r)
