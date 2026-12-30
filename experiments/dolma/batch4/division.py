from heuristics import *

# Replicate on remaining unused division combinations. Keep both exports fixed.
a = domain("/")
a = a[[z in nums[" "] and j in nums[" "] for i, j, z in a]]
fresh = np.vstack([a[1::3], a[2::3]])
np.random.default_rng(493).shuffle(fresh)
_, k, H = read("divMoreLock")["choice"]
assert k == 3
m = Decoder(29052)
hits = screen(m, fresh[10000:30000], "/", 0)


def match(hits):
    bins = collections.defaultdict(lambda: [[], []])
    for i, j, z in hits:
        if i == 0 or j < 10:
            continue
        bins[(len(str(i)), len(str(j)), z, i % j == 0, i // 25, j // 50)][
            int(j % 10 == 0)
        ].append([i, j, z])
    return np.array([pair for b, a in bins.values() for pair in zip(a, b)])


pairs4 = match(hits)
print(len(hits), len(pairs4), flush=True)
write("divConfirmPairs", pairs4)


def batch(m, H):
    return torch.cat(
        [evaluate(m, x.reshape(-1, 3), "/", H) for x in np.array_split(pairs4, 8)]
    )


for step in [29052, 29042]:
    m = Decoder(step)
    base = batch(m, [])
    edited = batch(m, H)
    controls = torch.stack(
        [
            batch(m, [j // 1536 * 1536 + (j + shift) % 1536 for j in H])
            for shift in [113, 355, 711, 881, 1267]
        ]
    )
    q = edited - controls.mean(0)
    diff = (q[:, 0] - q[:, 1]).numpy()
    keys = pairs4[:, 0, 1]
    means = [diff[keys == key].mean() for key in np.unique(keys)]
    write(
        "divConfirm" + str(step),
        dict(
            n=len(diff),
            denominators=len(means),
            base=ci(base),
            edit=ci(edited),
            controls=ci(controls.mean(0)),
            excess=ci(diff),
            byDivisor=ci(means),
            raw=diff,
        ),
    )
