from confirm_group import *

order = json.load(open("vote_choices.json"))["order"]
rank = [group[j] for j in order]
# Keep the higher-performing 32-member core except for several top units.
m = Decoder(29052)
x = inputs(768, 96)
setup(m, x)
ok = passes(torch.stack([kl([group], False)[0], *kl([group, []])], 1))
setup(m, x[ok][:24])
trials = []
for end in [24, 28, 32, 36, 40]:
    for k in [2, 4, 6, 8]:
        bg = rank[k:end]
        pair = [rank[:k:2], rank[1:k:2]]
        z = kl([bg] + [bg + p for p in pair]).mean(1)
        trials.append(
            (
                float(z[0] - z[1:].max() - 5 * (z[1:].max() - 0.135).relu()),
                end,
                k,
                z.tolist(),
            )
        )
_, end, k, z = max(trials)
print("best", end, k, z, flush=True)
bg = rank[k:end]
pair = [rank[:k:2], rank[1:k:2]]
ctl = [[controls[0][group.index(u)] for u in sub] for sub in pair]
write("vote_repair_choices", dict(trials=trials, bg=bg, alternatives=pair, matched=ctl))
for step in [29052, 29042]:
    m = Decoder(step)
    x = inputs(2496, 192)
    setup(m, x)
    z = torch.stack([kl([group], False)[0], *kl([group, []])], 1)
    if step == 29052:
        eligible = passes(z) & torch.tensor(np.isin(attrib(m, x), group).any(1))
    setup(m, x[eligible])
    a = kl([bg] + [bg + u for u in pair + ctl])
    r = dict(
        n=int(eligible.sum()),
        hosts=torch.where(eligible)[0].tolist(),
        qualified=int(passes(z)[eligible].sum()),
        loss=ci(a.T),
        adv=ci((a[3:] - a[1:3]).T),
        both=ci((a[1:3] <= 0.2).all(0) & (a[0] > 0.2)),
    )
    print(step, r["n"], r["loss"], r["adv"], flush=True)
    write("vote_repair" + str(step), r)
