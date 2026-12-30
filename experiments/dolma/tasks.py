from measure import *
from tokenizers import Tokenizer
from collections import defaultdict

T = Tokenizer.from_file(str(cache / steps[29052]["revision"] / "tokenizer.json"))


def tokens(s):
    return T.encode(s, add_special_tokens=False).ids


def one(s):
    a = tokens(s)
    return a[0] if len(a) == 1 else None


def tensor(x):
    return torch.tensor(x, device=device)


def grouped(items):
    groups = defaultdict(list)
    for i, (text, a, b) in enumerate(items):
        seq = tokens(text)
        if one(a) != None and one(b) != None:
            groups[len(seq)].append((i, seq, one(a), one(b)))
    return groups


def simple(m, items):
    result = torch.full((len(items), 3), torch.nan, device=device)
    for batch in grouped(items).values():
        for start in range(0, len(batch), 64):
            ids, x, a, b = map(tensor, zip(*batch[start : start + 64]))
            y = m.logits(m(x)[:, -1])
            idx = torch.arange(len(x), device=device)
            result[ids] = torch.stack(
                [
                    y[idx, a] - y[idx, b],
                    (y.argmax(1) == a).float(),
                    (y.argmax(1) == b).float(),
                ],
                1,
            )
    return result


def prompts():
    tasks = defaultdict(list)
    facts = "France:Paris Germany:Berlin Italy:Rome Spain:Madrid China:Beijing Russia:Moscow Japan:Tokyo India:Delhi Greece:Athens England:London Egypt:Cairo Canada:Ottawa Austria:Vienna Portugal:Lisbon Mexico:Mexico Brazil:Brasilia Sweden:Stockholm Norway:Oslo Ireland:Dublin Poland:Warsaw Turkey:Ankara Belgium:Brussels Australia:Canberra Thailand:Bangkok Denmark:Copenhagen".split()
    facts = [
        a.split(":")
        for a in facts
        if one(" " + a.split(":")[1]) is not None and not a.startswith("Mexico")
    ]
    demo = "Capital of France? A. Paris B. Rome\nAnswer: A\nCapital of Italy? A. Berlin B. Rome\nAnswer: B\nCapital of Germany? A. Berlin B. Paris\nAnswer: A\n"
    for i, (country, city) in enumerate(facts[3:], 3):
        wrong = facts[i - 1][1]
        for a, b, key, other in [(city, wrong, " A", " B"), (wrong, city, " B", " A")]:
            tasks["choice"].append(
                (demo + f"Capital of {country}? A. {a} B. {b}\nAnswer:", key, other)
            )
        for fmt in ["The capital of {} is", "The capital city of {} is"]:
            tasks["fact"].append((fmt.format(country), " " + city, " " + wrong))
        for value in [city, wrong]:
            tasks["evidence"].append(
                (
                    f"The capital of {country} is {value}. According to this text, the capital of {country} is",
                    " " + value,
                    " " + (wrong if value == city else city),
                )
            )
    words = "hot:cold big:small old:new good:bad day:night black:white high:low up:down long:short open:closed left:right true:false hard:soft fast:slow easy:difficult happy:sad rich:poor light:dark wet:dry young:old full:empty strong:weak".split()
    for w in words[5:]:
        a, b = w.split(":")
        tasks["opposite"].append(
            (
                "hot -> cold\nbig -> small\nold -> new\ngood -> bad\nday -> night\n"
                + a
                + " ->",
                " " + b,
                " " + a,
            )
        )
    for w in "house:maison book:livre water:eau dog:chien cat:chat sun:soleil sea:mer world:monde man:homme woman:femme school:école city:ville red:rouge black:noir life:vie day:jour night:nuit love:amour friend:ami time:temps".split():
        a, b = w.split(":")
        tasks["translation"].append(
            (
                "English: one\nFrench: un\nEnglish: two\nFrench: deux\nEnglish: "
                + a
                + "\nFrench:",
                " " + b,
                " " + a,
            )
        )
    for a, b in zip(
        "ball book pen shirt key cup hat car watch dog ring phone chair bag cat toy".split(),
        "box desk dog hat cup cat ring chair phone toy pen key bag book car ball".split(),
    ):
        for swap in [False, True]:
            text = (
                f"Box R contains the {a}. Box S contains the {b}. Box T contains the tree. "
                + ("Swap the items of Box S and Box R. " if swap else "")
                + "Question: Which item does Box R contain? Answer:"
            )
            tasks["swap"].append(
                (text, " " + (b if swap else a), " " + (a if swap else b))
            )
    for name in "Mary Susan Anna Lisa Sarah Emily Helen Laura Emma Kate Alice Amy Julia Maria Jane Lucy".split():
        for noun in ("sister", "bike"):
            tasks["plural"].append(
                (
                    f"When John saw {name} and her {noun}, he waved at",
                    " them" if noun == "sister" else " her",
                    " her" if noun == "sister" else " them",
                )
            )
    for op in "+-*/":
        for a in range(10):
            for b in range(10):
                ans = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else -1}[op]
                if ans >= 0 and ans == int(ans) and len(tokens(f"{a}{op}{b}=")) == 4:
                    tasks["arithmetic" + op.replace("/", "div")].append(
                        (f"{a}{op}{b}=", str(int(ans)), str((int(ans) + 1) % 10))
                    )
    return tasks


def pairs():
    nouns = "key book car dog tree bird house door girl boy student friend teacher doctor cat horse chair room bag window letter ticket picture story phone bottle table film building train song word person name garden road street shop box clock bank king queen child school office boat ship plate camera paper flower".split()
    nouns = [
        w
        for w in nouns
        if one(" " + w) != None
        and one(" " + w + "s") != None
        and w not in ["story", "box", "person", "child"]
    ]
    pp = []
    for j, n in enumerate(nouns):
        for plural in [False, True]:
            pp.append(
                (
                    "The "
                    + n
                    + ("s" if plural else "")
                    + " near the "
                    + ("river" if j % 2 else "trees"),
                    " are" if plural else " is",
                    " is" if plural else " are",
                )
            )
    io = []
    names = [
        x
        for x in "John Mary James Sarah Peter Jane Bob Alice Tom Anna Jack Emma Bill Susan Michael Lisa George Helen David Kate Paul Julie Mark Rachel Ben Amy Joe Lucy Adam Julia Frank Laura Nick Natalie Edward Elizabeth Daniel Emily Eric Maria Alex Linda Jim Karen Alan Nancy Sam Rose Max Anne Luke Claire Henry Victoria Will Diana".split()
        if one(" " + x) != None
    ]
    for a, b in zip(names[::2], names[1::2]):
        for c, d in ((a, b), (b, a)):
            for first, last in ((c, d), (d, c)):
                io.append(
                    (
                        f"When {first} and {last} went to the store. {d} gave a drink to",
                        " " + c,
                        " " + d,
                    )
                )
    return {"pp": pp, "io": io}


def clean_batch(items):
    g = max(grouped(items).values(), key=len)
    return tuple(map(tensor, zip(*g)))


def margin(m, h, a, b):
    x = h[:, -1]
    x = x * rms(x) * m.w["ln_f.weight"]
    return (x * (m.w["ff_out.weight"][a] - m.w["ff_out.weight"][b])).sum(-1)


def trace(m, x, a, b):
    records = {}

    def tap(i, old, y, p, A, q, k, h, v):
        records[i] = (old, v, p[:, -1], y[:, -1])

    y = m(x, tap)
    return records, margin(m, y, a, b)


def edit(m, x, a, b, sites, cache0):
    first = min(sites) // 12

    def change(i, old, y, p, A, q, k, h, v):
        if not any(j // 12 == i for j in sites):
            return
        z = v.clone()
        for j, scale in sites.items():
            if j // 12 == i:
                z[:, :, (j % 12) * 32 : (j % 12 + 1) * 32] *= scale
        h = old + F.linear(z, m.layer(i, "attn_out"))
        u, g = F.linear(
            h * rms(h) * m.layer(i, "ff_norm"), m.layer(i, "ff_proj")
        ).chunk(2, -1)
        y.copy_(h + F.linear(u * F.silu(g), m.layer(i, "ff_out")))

    y = m(x, change, start=first, hidden=cache0[first][0])
    return margin(m, y, a, b)


def behavior(m, items, selection=None, io=False):
    ix, x, a, b = clean_batch(items)
    assert len(ix) % 2 == 0 and (ix[::2] + 1 == ix[1::2]).all()
    n = (len(ix) // 8) * 4
    rec, base = trace(m, x, a, b)
    assert torch.equal(base, edit(m, x, a, b, {7: 1}, rec))
    drops = torch.stack([base - edit(m, x, a, b, {j: 0}, rec) for j in range(192)])
    primary = int(drops[:, :n].mean(1).argmax()) if selection is None else selection[0]
    result = dict(margin=base, drop=drops, ix=ix, n=n, primary=primary)
    if io:
        lost = base - drops[primary]
        cond = torch.stack(
            [lost - edit(m, x, a, b, {primary: 0, j: 0}, rec) for j in range(192)]
        )
        if selection is None:
            rank = (cond - drops)[:, :n].mean(1)
            rank[primary] = -torch.inf
            backup = int(rank.argmax())
        else:
            backup = selection[1]
        dose = torch.stack(
            [
                edit(m, x, a, b, {primary: t}, rec)
                - edit(m, x, a, b, {primary: t, backup: 0}, rec)
                for t in [0, 0.25, 0.5, 0.75, 1.0]
            ]
        )
        result.update(cond=cond, backup=backup, dose=dose)
        return result, (primary, backup)
    y = torch.where(a == a[0], 1.0, -1.0)
    h = rec[7][-1]

    def fit(y):
        z = h[:n] - h[:n].mean(0)
        return F.normalize(
            z.T @ torch.linalg.solve(z @ z.T + torch.eye(n, device=device), y[:n]),
            dim=0,
        )

    reader = fit(y)
    frozen = reader if selection is None else selection[1]

    def predict(r):
        return ((h - h[:n].mean(0)) @ r * y > 0).float()

    with torch.enable_grad():
        mid = rec[8][0].detach().requires_grad_()
        outx = m(x, hidden=mid, start=8)
        loss = F.cross_entropy(m.logits(outx[:, -1]), a, reduction="sum")
        grad = torch.autograd.grad(loss, mid)[0][:, -1]
    probes = torch.stack(
        [reader, frozen] + [fit(y[torch.randperm(len(y))]) for _ in range(8)]
    )
    proj = (grad @ probes.T).square()
    axes = []
    for j in range(6):
        R = (
            torch.eye(384, device=device)
            if j == 0
            else torch.linalg.qr(torch.randn(384, 384, device=device))[0]
        )
        z = h @ R
        torch.testing.assert_close(
            m.logits(z @ R.T), m.logits(h), atol=0.003, rtol=0.0003
        )
        z = z - z[:n].mean(0)
        r = (z[:n].T @ y[:n]) / z[:n].norm(dim=0).clamp_min(1e-9)
        axes.append(z[:, r.abs().argmax()] * r[r.abs().argmax()].sign())
    p = torch.stack([rec[i][2] for i in range(16)], 1)
    scores = (p[:n] * y[:n, None, None]).mean(0) / p[:n].std(0).clamp_min(1e-9)
    index = int(scores.abs().flatten().argmax()) if selection is None else selection[2]
    layer, unit = divmod(index, 1536)

    def ablate(i, old, new, prod, *rest):
        if i == layer:
            new[:, -1] -= prod[:, -1, unit, None] * m.layer(i, "ff_out")[:, unit]

    result.update(
        reader=reader,
        labels=y,
        refit=predict(reader),
        fixed=predict(frozen),
        proj=proj,
        energy=grad.square().sum(1),
        axes=torch.stack(axes),
        activation=p[:, layer, unit],
        unit=index,
        unit_drop=base - margin(m, m(x, ablate), a, b),
    )
    return result, (primary, frozen, index)


def spikes(m, ids, pick=None):
    states = []

    def hook(i, old, x, *rest):
        states.append(x)

    m(ids, hook)
    if pick is None:
        channels = states[9].abs().amax(1).mean(0).topk(3).indices
        pool = np.setdiff1d(np.arange(384), channels.cpu().numpy())
        pick = torch.cat(
            [
                channels[None],
                tensor(np.random.default_rng(1713).choice(pool, (5, 3), replace=False)),
            ]
        )
    x = states[9]

    def measure(h):
        return m.logits(m(ids, start=10, hidden=h)[:, -1])

    ref = measure(x)
    lp = ref.log_softmax(-1)
    result = []
    for group in pick:
        z = x.clone()
        z[:, :, group] = 0
        new = measure(z)
        result.append(
            torch.stack(
                [
                    (lp.exp() * (lp - new.log_softmax(-1))).sum(1),
                    (ref.argmax(1) != new.argmax(1)).float(),
                ]
            )
        )
    return dict(
        channels=pick,
        spikes=torch.stack([z[:, :, pick[0]] for z in states]),
        edit=torch.stack(result),
    ), pick


def sparse(m, x):
    ids = x[:, :63]
    gold = x[:, 1:64]
    clean = {}

    def capture(i, old, y, p, A, q, k, h, v):
        up, g = F.linear(
            h * rms(h) * m.layer(i, "ff_norm"), m.layer(i, "ff_proj")
        ).chunk(2, -1)
        clean[i] = torch.where((up < 0) & (g < 0), p, 0)

    base = m.logits(m(ids, capture))
    lp = base.log_softmax(-1)
    r = {}
    for n, kind in (
        [(1536, "top")]
        + [(n, k) for n in (96, 192, 384) for k in ("top", "random")]
        + [(96, k) for k in ("own", "reverse", "donor")]
    ):

        def edit(i, old, y, p, A, q, k, h, v):
            score = p.abs() if kind != "random" else torch.rand_like(p)
            idx = score.topk(n).indices
            z = torch.zeros_like(p)
            if kind == "own":
                z = clean[i].clone()
            if kind == "reverse":
                z = clean[i].flip(1)
            if kind == "donor":
                z = clean[i].roll(1, 0)
            z.scatter_(2, idx, p.gather(2, idx))
            y.copy_(h + F.linear(z, m.layer(i, "ff_out")))

        new = m.logits(m(ids, edit))
        if n == 1536:
            torch.testing.assert_close(new, base)
        q = new.log_softmax(-1)
        r[kind + str(n)] = torch.stack(
            [
                -q.gather(-1, gold.unsqueeze(2)).squeeze(-1).mean(1),
                (lp.exp() * (lp - q)).sum(-1).mean(1),
            ]
        )
    return r


def comm(m):
    r = []
    for i in range(15):
        a = F.normalize(m.layer(i, "ff_out").T)
        b = F.normalize(m.layer(i + 1, "ff_proj")[:1536])
        c = a @ b.T
        z = c.abs().max(1)
        r.append(
            torch.stack(
                [
                    c.gather(1, z.indices[:, None]).flatten(),
                    z.indices.float(),
                    c.square().mean(1),
                    c[torch.arange(len(a)), torch.randperm(len(a))],
                ]
            )
        )
    return torch.stack(r)


def line(m, ids):
    vocab = json.loads((cache / "vocab.json").read_text())
    lengths = tensor([len(w) for w in vocab])
    x = ids[:, :64]
    width = lengths[x].cumsum(1)
    records = {}

    def hook(i, old, y, *args):
        if i in [3, 7, 11, 15]:
            records[i] = y[:, [15, 31, 47, 63]]

    m(x, hook)
    r = {"counts": width[:, [15, 31, 47, 63]]}
    for i, h in records.items():
        for j in range(4):
            u = h[:, j]
            z = u - u[:256].mean(0)
            target = r["counts"][:, j].float()
            train = target[:256]
            gram = z[:256] @ z[:256].T + torch.eye(256, device=device)
            pred = (
                z[256:] @ z[:256].T @ torch.linalg.solve(gram, train - train.mean())
                + train.mean()
            )
            r[f"l{i}p{j}"] = pred
    return r


def main():
    ids = panel()
    tests = prompts()
    names = pairs()
    print("stimuli", [(k, len(v)) for k, v in {**tests, **names}.items()], flush=True)
    (out / "stimuli.json").write_text(json.dumps({**tests, **names}))
    fixed = None
    iofixed = None
    channels = None
    for s in [29052, 29042] + [s for s in sorted(steps) if s < 29042]:
        try:
            while (
                not (out / f"{s}.json").exists() and not Path("recovery.exit").exists()
            ):
                time.sleep(3)
            torch.manual_seed(1713)
            m = load(s)
            qualify(m)
            t = time.monotonic()
            with torch.no_grad():
                if s >= 29042:
                    if channels is None:
                        _, channels = spikes(m, ids[32:288, :64])
                    q, _ = spikes(m, ids[288:, :64], channels)
                    save(f"spikes{s}", q)
                    save(f"sparse{s}", sparse(m, ids[288:320]))
                    save(f"line{s}", line(m, ids[32:]))
                    io, iofixed = behavior(m, names["io"], iofixed, True)
                    save(f"io{s}", io)
                pp, fixed = behavior(m, names["pp"], fixed)
                save(f"pp{s}", pp)
                r = {k: simple(m, v) for k, v in tests.items()}
                r["comm"] = comm(m)
                save(f"tasks{s}", r)
                print(
                    s,
                    stamp(),
                    time.monotonic() - t,
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
