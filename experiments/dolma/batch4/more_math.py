from heuristics import *

# Use untouched combinations only. Exhaust remaining compact questions for +/-/*,
# use a fresh random subset for division.  Require 100 correct on each side.
for op, name in zip("+-*/", ["add", "sub", "mul", "div"]):
    a = domain(op)
    a = a[[z in nums[" "] and j in nums[" "] for i, j, z in a]]
    fresh = []
    for k in range(3):
        q = a[k::3]
        if name in ["add", "sub"]:
            q = q[(len(q) + 1) // 2 if k < 2 else 3000 :]
        elif not k:
            continue
        fresh.extend(q)
    fresh = np.array(fresh)
    np.random.default_rng(493).shuffle(fresh)
    if op == "/":
        fresh = fresh[:10000]
    tr, te = np.array_split(fresh, 2)
    m = Decoder(29052)
    hits = screen(m, tr, op, 0)
    choice = select(m, hits[:512], op) if len(hits) >= 20 else None
    write(name + "MoreLock", dict(n=len(tr), hits=hits, choice=choice))
    test = screen(m, te, op, 0)
    print(name, len(tr), len(hits), len(te), len(test), choice, flush=True)
    result = dict(n=len(te), hits=test)
    if choice:
        _, k, H = choice
        a = pairs(test, k, op)[:512]
        result["pairs"] = a
        if len(a) >= 2:
            for step in [29052, 29042]:
                m = Decoder(step)
                base, edit, ctrl = [
                    evaluate(m, a.reshape(-1, 3), op, h)
                    for h in [[], H, [j // 1536 * 1536 + (j + 711) % 1536 for j in H]]
                ]
                q = edit - ctrl
                result[step] = dict(
                    n=len(a),
                    base=ci(base),
                    edit=ci(edit),
                    ctrl=ci(ctrl),
                    excess=ci(q[:, 0] - q[:, 1]),
                    paired=ci((edit - base)[:, 0] - (edit - base)[:, 1]),
                )
    write(name + "More", result)
