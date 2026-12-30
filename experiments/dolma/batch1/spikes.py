from common import *
from measure import sink

ref = np.median(np.load(cache / "outputs/confirm29052.npz")["spike"][3:], 1)
for step in [29052, 29042]:
    m = Decoder(step)
    old = np.load(raw / f"{step}.npz")
    info = {}
    maps = []
    sp = []
    for mode, T in [
        ("natural", 64),
        ("short", 32),
        ("long", 128),
        ("eos", 64),
        ("shuffle", 64),
        ("the", 64),
    ]:
        ids = fresh()[:128, :T].clone()
        if mode == "eos":
            ids[:, 0] = 50279
        if mode == "the":
            ids[:, 0] = 253
        if mode == "shuffle":
            ids = ids.gather(
                1,
                torch.rand(
                    ids.shape, generator=torch.Generator().manual_seed(752)
                ).argsort(1),
            )
        uniform = torch.ones(T, T).tril()
        assert not sink(uniform / uniform.sum(1, keepdim=True))
        a = []
        for b in ids.split(16):
            z = []
            r = []

            def hook(i, old, x, p, A, *args):
                v, k = A.mean(2)[:, :, : T // 2].max(2)
                z.append(torch.stack([v, k], -1))
                if mode == "natural":
                    med = x.abs().flatten(1).median(1).values
                    q = x.abs() / med[:, None, None]
                    r.append(
                        (
                            x[:, :, [315, 14, 367]],
                            med,
                            (q > 100).sum(1),
                            (q > 100).any(2),
                        )
                    )

            m(b, hook)
            a.append(torch.stack(z, 1))
            if r:
                sp.append([torch.stack(s, 1) for s in zip(*r)])
        mass, key = torch.cat(a).unbind(-1)
        f = mass > 0.3
        saved = old["sink_" + mode] if mode != "the" else f.numpy()
        info[mode] = dict(
            original=ci(saved.mean((1, 2))),
            fresh=ci(f.float().mean((1, 2))),
            mass=ci(mass.mean((1, 2))),
            at_zero=float((key[f] == 0).float().mean()),
        )
        for i, h in np.ndindex(16, 12):
            keys = key[:, :, h][:, i][f[:, i, h]].long().bincount()
            maps.append(
                [
                    mode,
                    i,
                    h,
                    len(saved),
                    int(saved[:, i, h].sum()),
                    int(f[:, i, h].sum()),
                    *ci(mass[:, i, h]),
                    " ".join(f"{j}={n}" for j, n in enumerate(keys.tolist()) if n),
                ]
            )
        print(step, mode, info[mode], flush=True)
    with open(D / f"heads{step}.csv", "w") as file:
        w = csv.writer(file)
        w.writerow(
            "mode block head prevalence_n hits fresh_hits_128 mass lo hi winning_keys".split()
        )
        w.writerows(maps)
    x, med, count, pos = [torch.cat(s) for s in zip(*sp)]
    a = x[:, :, 0]
    rel = a.abs() / med[:, :, None]
    ratio = a[:, :, 1:] / a[:, :, :1]
    mid = slice(6, 14)
    stable = (abs(ratio / torch.tensor(ref) - 1) < 0.2).all(2)
    joint = (rel > 100).all(2) & (x.abs().argmax(2) == 0).all(2)
    transient = (a.abs() > torch.maximum(a[:, 0:1].abs(), a[:, -1:].abs())).all(2)
    event = (joint & stable & transient & (pos.sum(2) <= 3))[:, mid].all(1)
    prev = np.load(cache / f"outputs/confirm{step}.npz")["spike"]
    info["spike"] = dict(
        ref=ref.tolist(),
        event=ci(event),
        stable=ci(stable[:, mid].all(1)),
        joint=ci(joint[:, mid].all(1)),
        kl=ci(prev[1] - prev[2]),
        layers=[],
    )
    for i in range(16):

        def quant(y):
            return np.round(np.quantile(y, [0.05, 0.5, 0.95], axis=0), 5).tolist()

        info["spike"]["layers"].append(
            dict(
                block=i,
                raw=quant(a[:, i]),
                relative=quant(rel[:, i]),
                ratios=quant(ratio[:, i]),
                joint=ci(joint[:, i]),
                channels={j: n for j, n in enumerate(count[:, i].sum(0).tolist()) if n},
                positions={j: n for j, n in enumerate(pos[:, i].sum(0).tolist()) if n},
            )
        )
    print(info["spike"]["event"])
    write("spikes" + str(step), info)
