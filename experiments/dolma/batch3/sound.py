from article import *

a = load("article_search")
group = max(a["trials"])[1]
hubs = a["hubs"]
f = np.array(a["frequencies"])
layers = {k // 1536 for k in group}
controls = []
for j in range(5):
    ctrl = []
    for u in group:
        v = next(
            int(k)
            for k in np.argsort(abs(f - f[u]))
            if k // 1536 == u // 1536 and k not in group + hubs + sum(controls, [])
        )
        ctrl.append(v)
    controls.append(ctrl)
words = [
    list(filter(one, s.split()))
    for s in [
        "hour honest honor heir FBI NFL HTML MRI NBA NHL LCD NGO SSL XML SUV LED MP3 RPG FAQ SMS MBA",
        "house happy hard heavy CEO VIP PDF DVD BBC CNN TV PC GPS CD DNA BMW USB",
        "apple idea orange event island artist adult uncle unusual umbrella egg easy important old interesting open office example extra",
        "unit union university unique useful user European uniform universal one united urbanization usual utility used youth United US UK EU UN",
    ]
]
# remove ambiguous pronunciations and non-vowel spelling
words = [
    [s for s in row if s not in ("FAQ", "urbanization", "youth", "USB")]
    for row in words
]
write("sound_lock", [group, controls, words])
print(group, controls, words, flush=True)


def run(m, x):
    def edit(remove):
        def hook(i, o, y, p, *_):
            if i in layers:
                ix = [u % 1536 for u in remove if u // 1536 == i]
                y[:, -1] -= p[:, -1, ix] @ m.layer(i, "ff_out")[:, ix].T

        return m.logits(m(x, hook)[:, -1])[:, [token(s) for s in sum(words, [])]]

    return torch.stack(
        [edit([]), edit(group), torch.stack([edit(c) for c in controls]).mean(0)]
    )


for step in [29052, 29042]:
    m = Decoder(step)
    x = fresh()[1344:1472, :16].clone()
    x[:, -1] = token("an")
    z = torch.cat([evals(m, b, group, hubs) for b in x.split(32)])
    null = torch.cat([evals(m, b, controls[0], hubs) for b in x.split(32)])
    y = x.clone()
    y[:, -1] = token("a")
    d = torch.cat([run(m, b) - run(m, c) for b, c in zip(x.split(32), y.split(32))], 1)
    data = []
    diff = []
    for j, (v, c) in enumerate(zip(*[iter(d.split(list(map(len, words)), 2))] * 2)):
        n = min(v.size(2), c.size(2))
        q = v[:, :, :n] - c[:, :, :n]
        t = torch.stack([q[0], q[1], q[2], q[0] - q[1], q[2] - q[1]])
        data.append(dict(n=n, hosts=stats(t.mean(2).T), words=stats(t.mean(1).T)))
        diff.append(t.mean(1).tolist())
    out = dict(
        hits=int(passes(z).sum()),
        null=int(passes(null).sum()),
        kl=stats(z),
        advantage=stats(passes(z).float() - passes(null).float()),
        by_spelling=data,
    )
    print(step, out, flush=True)
    write("sound" + str(step), dict(**out, raw=diff))
