from common import *
from lexical import early
from collections import Counter
from scipy.stats import binomtest


def layers(m, x):
    it = early(m, x)
    return torch.stack([next(it)[1] for i in range(2)], 2)


disc = panel()[32:288, :128]
freq = Counter(disc.flatten().tolist())
norm = [s.lower().strip() for s in vocab]
words = [
    w for w, n in Counter(norm[i] for i in disc.flatten()).most_common() if w.isalpha()
][:10]
groups = [[j for j, s in enumerate(norm) if s == w] for w in words]
for step in [29052, 29042]:
    m = Decoder(step)
    if step == 29052:
        x = torch.cat([layers(m, b).flatten(2) for b in disc.split(8)]).flatten(0, 1)
        y = torch.stack(
            [torch.isin(disc.flatten(), torch.tensor(g)) for g in groups]
        ).float()
        r = F.normalize(y - y.mean(1, True)) @ F.normalize(x - x.mean(0), dim=0)
        sel = []
        for j, w in enumerate(words):
            u = int(r[j].abs().argmax())
            sel.append((w, u, int(r[j, u].sign()), float(r[j, u] ** 2)))
        if ("the", 443) not in [s[:2] for s in sel]:
            sel.append(("the", 443, int(r[words.index("the"), 443].sign()), 0))
        write("word_choices", sel)
        del x
    result = {}
    test = fresh()
    counts = Counter(test.flatten().tolist())
    for w, u, sign, score in sel:
        variants = groups[words.index(w)]
        out = {}
        for v in variants:
            if not freq[v] and w != "the":
                continue
            c = min(
                (k for k in freq if norm[k] != w and norm[k].isalpha()),
                key=lambda k: abs(freq[k] - freq[v]),
            )
            b = test[:128, :16].repeat(2, 1)
            b[:128, -1] = v
            b[128:, -1] = c
            z = torch.cat(
                [layers(m, q)[:, -1, u // 1536, u % 1536] for q in b.split(32)]
            )
            diff = sign * (z[:128] - z[128:])
            wins = int((diff > 0).sum())
            out[vocab[v]] = dict(
                control=vocab[c],
                discovery_counts=[freq[v], freq[c]],
                natural_n=counts[v],
                difference=ci(diff, 0.05 / 100),
                wins=wins,
                lower=binomtest(wins, 128).proportion_ci(1 - 0.05 / 100).low,
            )
        result[f"{w} {u // 1536}.{u % 1536}"] = out
        print(
            step,
            w,
            u,
            [(k, a["wins"], a["natural_n"]) for k, a in out.items()],
            flush=True,
        )
    a = np.load(cache / f"outputs/correct{step}.npz")
    group = a["exact1strata"] * 64 + np.arange(64512) % 63
    y = a["exact1arm"] > 0
    assert np.array_equal(
        y, np.load(cache / "replacement.npy")[:, :-1].flatten() == 457
    )
    z = a["exact1values"][:, 1:].flatten()
    used = set()
    pairs = []
    for j in np.where(y)[0]:
        if j // 63 in used:
            continue
        for k in np.where((group == group[j]) & ~y)[0]:
            if k // 63 not in used and k // 63 != j // 63:
                used.update([j // 63, k // 63])
                pairs.append((int(j), int(k)))
                break

    def compare(d):
        rng = np.random.default_rng(193)
        null = rng.choice([-1, 1], (10000, len(d))) @ d / len(d)
        return dict(
            n=len(d),
            effect=ci(d),
            null95=np.quantile(null, [0.025, 0.975]).tolist(),
            p=float((1 + (null >= d.mean()).sum()) / 10001),
        )

    j, k = np.array(pairs).T
    result["previous"] = dict(pairs=pairs, natural=compare(z[j] - z[k]))
    b = test[128:384, :32].clone()
    b[b[:, -2] == 457, -2] = 13
    q = b.clone()
    q[:, -2] = 457
    p = torch.cat([layers(m, v)[:, -1, 1, 408] for v in torch.cat([q, b]).split(16)])
    result["previous"]["paired"] = compare((p[:256] - p[256:]).numpy())
    print(result["previous"]["natural"], result["previous"]["paired"])
    write("lex" + str(step), result)
