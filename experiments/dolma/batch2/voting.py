from confirm_group import *

assert all(
    json.load(open(f"community{s}.json"))["hits"][0] >= 10 for s in [29052, 29042]
)
# Discovery dropout and complementary split tests in the qualified layer set.
m = Decoder(29052)
x = inputs(0, 32)
setup(m, x)


def losses(c):
    return kl([c] + [c[:j] + c[j + 1 :] for j in range(len(c))] + [[]])


d = losses(group)
order = (d[1:-1] - d[:1]).mean(1).argsort(descending=True).tolist()
subsets = [group[::2], group[1::2]] + [
    [group[j] for j in order[:k]] for k in [2, 4, 8, 16, 32]
]
for k in [1, 2, 4, 8]:
    subsets.append([group[j] for j in order[k:]])
write("vote_choices", dict(order=order, subsets=subsets, discovery=d.mean(1).tolist()))
for step in [29052, 29042]:
    m = Decoder(step)
    x = inputs(1664, 128)
    setup(m, x)
    # Same qualifying criterion, fresh hosts. Preserve all-host results as well.
    z = torch.stack([kl([group], False)[0], *kl([group, []])], 1)
    ix = passes(z) & torch.tensor(np.isin(attrib(m, x), group).any(1))
    print(step, int(ix.sum()), flush=True)
    setup(m, x[ix])
    r = {}
    for name, c in [("group", group), ("matched", controls[0])]:
        a = losses(c)
        base = a[0]
        single = a[1:-1] - base
        total = a[-1] - base
        gap = total - single.sum(0)
        r[name] = dict(
            base=ci(base),
            single=ci(a[1:-1].T),
            single_max=float(a[1:-1].mean(1).max()),
            joint=ci(total),
            additive=ci(single.sum(0)),
            excess=ci(gap),
        )
        if name == "group":
            g = gap
            sub = kl(subsets)
            r["subsets"] = ci(sub.T)
            r["n"] = int(ix.sum())
        else:
            r["advantage"] = ci(g - gap)
        print(name, r[name]["single_max"], r[name]["excess"], flush=True)
    write("votes" + str(step), r)
