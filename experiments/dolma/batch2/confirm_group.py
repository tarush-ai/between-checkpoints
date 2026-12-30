from groups import *
from replay import Last
from scipy.stats import binomtest

trials = json.load(open("group_search.json"))
hubs = json.load(open("graph.json"))["hubs"]
group = max(trials, key=lambda row: row[0])[1]
layers = sorted(set(u // 1536 for u in group))


def inputs(first, n):
    x = fresh()[first : first + n, :16].clone()
    tail = enc(" http://www")
    x[:, -len(tail) :] = torch.tensor(tail)
    return x


def setup(m, x):
    global last, lp
    last = Last(m, x.tolist())
    last.check()
    lp = m.logits(last.out).log_softmax(1)


def kl(sets, retain=True):
    masks = torch.full((len(sets), 16 * 1536), not retain, dtype=torch.bool)
    for j, s in enumerate(sets):
        masks[j, list(s) + (hubs if retain else [])] = retain
    a = []
    ix = torch.arange(last.n).repeat(len(sets))
    which = torch.arange(len(sets)).repeat_interleave(last.n)
    for b in torch.arange(len(ix)).split(128):

        def edit(i, p):
            return p * masks[which[b], i * 1536 : (i + 1) * 1536] if i in layers else p

        z = last.run(ix[b], edit, min(layers))[0]
        new = last.m.logits(z).log_softmax(1)
        a.append((lp[ix[b]].exp() * (lp[ix[b]] - new)).sum(1))
    return torch.cat(a).reshape(len(sets), last.n)


rng = np.random.default_rng(374)
freq = np.bincount(np.load("attr.npy").flatten(), minlength=21504)
controls = []
for _ in range(3):
    c = []
    for u in group:
        pool = [
            k
            for k in range(u // 1536 * 1536, u // 1536 * 1536 + 1536)
            if k not in group + hubs + c
        ]
        pool.sort(key=lambda k: abs(freq[u] - freq[k]))
        c.append(int(rng.choice(pool[:12])))
    controls.append(c)
write(
    "group_choices",
    dict(units=[divmod(j, 1536) for j in group], controls=controls, layers=layers),
)
if __name__ == "__main__":
    for step in [29052, 29042]:
        m = Decoder(step)
        x = inputs(1536, 128)
        a = attrib(m, x)
        eligible = np.isin(a, group).any(1)
        setup(m, x)
        sets = [group] + controls
        nec = kl(sets, False)
        suff = kl(sets + [[]])
        Z = torch.stack([nec, suff[:-1], suff[-1].expand_as(nec)], 2)
        torch.testing.assert_close(
            Z[0, :4], evals(m, x[:4], group, hubs), atol=0.002, rtol=0.002
        )
        events = torch.stack([passes(z) for z in Z])
        events[:, ~eligible] = False
        r = dict(
            eligible=int(eligible.sum()),
            stats=ci(Z.transpose(0, 1)),
            hits=events.sum(1).tolist(),
            interval=list(binomtest(int(events[0].sum()), 128).proportion_ci()),
            excess=ci(events[0].float() - events[1:].float().mean(0)),
            events=events[0].tolist(),
        )
        print(step, r["hits"], r["stats"][0], flush=True)
        write("community" + str(step), r)
