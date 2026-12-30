from confirm_group import *

order = json.load(open("vote_choices.json"))["order"]
rank = [group[j] for j in order]
# Freeze alternatives from discovery, using qualifying prompts only.
m = Decoder(29052)
x = inputs(512, 96)
setup(m, x)
ok = passes(torch.stack([kl([group], False)[0], *kl([group, []])], 1))
setup(m, x[ok][:20])
trials = []
for k in [2, 3, 4, 5, 6, 8, 10]:
    bg = rank[k:]
    sets = [bg + [j] for j in rank[:k]]
    z = kl([bg] + sets).mean(1)
    best = z[1:].argsort()[:2]
    trials.append(
        [
            float(z[0] - z[1:][best].max()),
            float(z[1:][best].max()),
            k,
            best.tolist(),
            z.tolist(),
        ]
    )
print(trials, flush=True)
_, _, k, ix, _ = max(trials, key=lambda t: t[0] - 3 * max(0, t[1] - 0.17))
bg = rank[k:]
chosen = [rank[j] for j in ix]
ctl = [controls[0][group.index(u)] for u in chosen]
write("replacements", dict(trials=trials, background=bg, choices=chosen, control=ctl))
for step in [29052, 29042]:
    m = Decoder(step)
    x = inputs(2304, 192)
    setup(m, x)
    z = torch.stack([kl([group], False)[0], *kl([group, []])], 1)
    if step == 29052:
        eligible = passes(z) & torch.tensor(np.isin(attrib(m, x), group).any(1))
    setup(m, x[eligible])
    a = kl([bg] + [bg + [u] for u in chosen + ctl])

    def gap(c):
        z = kl([c] + [c[:j] + c[j + 1 :] for j in range(len(c))] + [[]])
        d = z[1:-1] - z[0]
        return z[-1] - z[0], d.sum(0), z[1:-1].mean(1)

    total, add, single = gap(group)
    rt, ra, _ = gap(controls[0])
    r = dict(
        n=int(eligible.sum()),
        hosts=torch.where(eligible)[0].tolist(),
        qualified=int(passes(z)[eligible].sum()),
        loss=ci(a.T),
        adv=ci((a[3:] - a[1:3]).T),
        joint=ci(total),
        add=ci(add),
        excess=ci(total - add),
        vs_random=ci(total - add - rt + ra),
        single=single.tolist(),
    )
    print(step, r["n"], r["loss"], r["adv"], flush=True)
    write("substitute" + str(step), r)
