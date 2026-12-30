from people import *

m = Decoder(29052)
g = io(m, N[:24], formats[4], screen=True)
rank = [list(divmod(k, 12)) for k in g.flatten().argsort(descending=True).tolist()]
base = io(m, N[:24], formats[4])
trials = []
for k in [1, 2, 4, 8, 16, 32]:
    v = io(m, N[:24], formats[4], rank[:k])
    trials.append((k, (base - v).mean(0).tolist()))
print(trials, flush=True)
k = next((k for k, v in trials if min(v) > 1), max(trials, key=lambda r: min(r[1]))[0])
sel = rank[:k]
ctrl = []
for i, j in sel:
    ctrl.append(
        next(
            [i, (j + d) % 12]
            for d in range(1, 12)
            if [i, (j + d) % 12] not in sel + ctrl
        )
    )
write("routing_lock", [trials, sel, ctrl])
for step in [29052, 29042]:
    m = Decoder(step)
    res = []
    for fmt in [
        "The two neighbors, {} and {}, were chatting. {} said goodbye to",
        "The two classmates, {} and {}, were outside. {} said hello to",
        "In the hallway, {} and {} were talking. {} handed a book to",
    ]:
        a = io(m, N[24:], fmt)
        row = dict(fmt=fmt, gap=stats(a))
        if min(v[1] for v in row["gap"]) > 0:
            b = io(m, N[24:], fmt, sel)
            c = io(m, N[24:], fmt, ctrl)
            row.update(
                swap=stats(b), control=stats(c), loss=stats(a - b), excess=stats(c - b)
            )
        print(step, row, flush=True)
        res.append(row)
    write("routing" + str(step), res)
