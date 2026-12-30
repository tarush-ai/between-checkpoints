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


for step in [29052, 29042]:
    m = Decoder(step)
    res = {"max_logit_errors": verify(m)}
    print(res, flush=True)
    for name in names:
        rows = [json.loads(s) for s in open(D / "inputs" / (name + ".jsonl"))]
        seen = set()
        items = []
        for j in np.random.default_rng(217).permutation(len(rows)):
            pair = [rows[j]["sentence_" + k] for k in ["good", "bad"]]
            if seen.intersection(pair):
                continue
            seen.update(pair)
            items.extend(pair)
            if len(items) >= 1000:
                break
        assert len(items) >= 400
        n = len(items) // 4 * 2
        if step == 29052:
            tr = extract(m, items[:n])
            tr -= tr.mean(1, True)
            cov = tr.transpose(1, 2) @ tr
            y = torch.tensor([1.0, -1.0]).repeat(n // 2)
            fit = F.normalize(
                torch.linalg.solve(
                    cov
                    + 0.001
                    * cov.diagonal(dim1=1, dim2=2).mean(1)[:, None, None]
                    * torch.eye(384),
                    tr.transpose(1, 2) @ y,
                ),
                dim=1,
            )

            def match(a):
                c = corr(a)
                j = c.abs().argmax(1)
                return j, c[torch.arange(16), j].sign()

            matches = [match(tr)] + [match(tr @ Q) for Q in q.float()]
            np.savez(
                D / (name + ".npz"),
                fit=fit,
                indices=torch.stack([j for j, s in matches]),
                signs=torch.stack([s for j, s in matches]),
            )
        p = np.load(D / (name + ".npz"))
        test = extract(m, items[n:])

        def score(i, a):
            return corr(a)[torch.arange(16), p["indices"][i]] * p["signs"][i]

        native = score(0, test)
        rand = torch.stack([score(i + 1, test @ Q) for i, Q in enumerate(q.float())])
        best = corr((test * torch.tensor(p["fit"])[:, None, :]).sum(2, True)).flatten()
        res[name] = dict(
            n=(len(items) - n) // 2,
            axes=p["indices"][0].tolist(),
            native=native.tolist(),
            random=rand.mean(0).tolist(),
            fitted=best.tolist(),
            rotations=rand.mean(1).tolist(),
        )
        print(
            step,
            name,
            res[name]["n"],
            native.mean().item(),
            rand.mean().item(),
            best.mean().item(),
            flush=True,
        )
    a = np.array(
        [[np.mean(res[k][t]) for t in ["native", "random", "fitted"]] for k in names]
    )
    res["summary"] = ci(np.c_[a, a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])
    write("axes" + str(step), res)
