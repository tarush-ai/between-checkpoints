from live import *

templates = [
    "Gazetteer entry for {},",
    "Travel guide to {},",
    "{} is the capital city of",
    "{} is located in the country of",
    "Atlas correction: {} lies in {}. {} lies in {}.\n{} lies in",
    "Regional register\n{} => {}\n{} => {}\n{} =>",
    "The {} past the {}",
    "The {} close to the {}",
    "The {} uphill from the {}",
    "The {} under the old {}",
]


def facts(r):
    a = [
        (s["city"], s["country"])
        for s in json.loads(Path("../batch2/inputs/cities.jsonl").read_text())
        if s["city"]
        and s["country"]
        and one(s["country"])
        and s["country"].lower() not in s["city"].lower()
    ]
    rng = np.random.default_rng(599)
    rng.shuffle(a)
    return a[40 * r : 40 * r + 40]


def route(m, r):
    a = facts(r)
    pr = []
    T = []
    for j, (city, correct) in enumerate(a):
        other, alt = a[j ^ 1]
        T.append([token(correct), token(alt)])
        u, v = ["Zanvik" + str(40 * r + k) for k in [j, j ^ 1]]
        p = [templates[k].format(city) for k in [r, 2 + r]]
        for city1, city2 in [(city, other), (u, v)]:
            for first in [True, False]:
                for b, c in [(correct, alt), (alt, correct)]:

                    def fmt(x, y, q):
                        return templates[4 + r].format(
                            *(x, b, y, c, q) if first else (y, c, x, b, q)
                        )

                    p.append(fmt(city1, city2, city1))
        # Keep both answers and order, change query identity or break the query-key match.
        for query in [other, u]:
            p.append(templates[4 + r].format(city, alt, other, correct, query))
        pr += p
    Y = torch.tensor(T)
    d = (m.w["ff_out.weight"][Y[:, 0]] - m.w["ff_out.weight"][Y[:, 1]]) * m.w[
        "ln_f.weight"
    ]
    L = Live(m, list(map(enc, pr)))
    z = L.out.view(40, 12, 384)
    gap = (z * rms(z) * d[:, None]).sum(-1)
    top = m.logits(z[:, :2]).argmax(-1) == Y[:, 0, None]
    # Patch contextual retrieval at final query from correct, reversed, or anonymous query.
    repairs = []
    for i in (7, 12):
        x = L.layers[i][0].view(40, 12, 384)
        for src in [0, 2, 4, 10, 11]:

            def hook(k, y, ff):
                if k == 12 * i:
                    y = y.view(40, 12, 384).clone()
                    y[:, 3] = y[:, src]
                    return y.flatten(0, 1)
                return y

            edited = L.run5(i, edit=hook).view(40, 12, 384)[:, 3]
            repairs.append((edited * rms(edited) * d).sum(1) - gap[:, 3])
    return dict(gap=gap, top=top, patch=torch.stack(repairs, 1))


def words(r):
    a = [w for w in load("../nouns") if w not in ["barn", "pole", "bench", "horse"]]
    np.random.default_rng(560).shuffle(a)
    return a[120 * r : 120 * r + 120]


def feature(m, r, frozen):
    p = [
        templates[6 + 2 * r + (i >= 32)].format(
            w + s, ["barn", "pole", "bench", "horse"][2 * r + (i >= 32)] + b
        )
        for i, w in enumerate(words(r))
        for b in ["", "s"]
        for s in ["", "s"]
    ]
    L = Live(m, list(map(enc, p)))
    S = L.states()[1:]
    y = torch.tensor([[1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0]]).repeat(1, 120)
    fit = unit(y[:, :128] @ S[:, :128])
    if frozen is None:
        return fit
    dirs = torch.stack([fit, frozen])
    scores = torch.einsum("lnh,flkh->flkn", S, dirs)
    threshold = scores[..., :128].mean(-1, keepdim=True)
    acc = (
        ((scores - threshold) * y > 0)
        .float()[..., 128:]
        .reshape(2, 16, 2, 88, 4)
        .mean(-1)
    )
    d = (m.w["ff_out.weight"][token("is")] - m.w["ff_out.weight"][token("are")]) * m.w[
        "ln_f.weight"
    ]
    cost = []
    for i in range(16):
        h = S[i]
        directions = dirs[:, i].flatten(0, 1)
        diff = torch.stack([h[torch.arange(len(p)) ^ k] - h for k in [1, 2, 1, 2]])
        size = (diff * directions[:, None]).sum(-1, keepdim=True)
        vec = directions[:, None] * size
        edits = torch.cat([vec, vec.roll(31, -1)])
        z = L.run5(i + 1, (h + edits).flatten(0, 1)).reshape(8, len(p), 384)
        loss = (((L.out * rms(L.out) - z * rms(z)) @ d) * y.repeat(4, 1))[:, 128:]
        cost.append(loss.reshape(2, 2, 2, 88, 4).mean(-1))
    return dict(acc=acc, cost=torch.stack(cost, 1), align=(fit * frozen).sum(-1))


if __name__ == "__main__":
    for r in [0, 1]:
        fixed = feature(Decoder(29052), r, None)
        save(f"items{r}", dict(facts=facts(r), lemmas=words(r)))
        for st in sorted(steps):
            path = Path(f"r{r}_{st}.npz")
            if path.exists():
                continue
            m = Decoder(st)
            np.savez_compressed(path, **route(m, r), **feature(m, r, fixed))
            print(r, st, flush=True)
