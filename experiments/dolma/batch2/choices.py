from base import *
import random


def panelq():
    banned = "France Germany Italy Spain China Russia Japan India Greece England Egypt Canada Austria Portugal Mexico Brazil Sweden Norway Ireland Poland Turkey Belgium Australia Thailand Denmark Copenhagen Israel Bolivia Netherlands Switzerland Sri South".split()
    pairs = [
        (r["country"], r["city"])
        for r in json.load(open("inputs/cities.jsonl"))
        if r["city"]
        and r["country"].split()[0] not in banned
        and r["country"].isascii()
        and r["city"].isascii()
    ]
    random.Random(95).shuffle(pairs)
    return [(a, b, pairs[(j + 1) % len(pairs)][1]) for j, (a, b) in enumerate(pairs)]


def prompt(row, order, fmt, para=0):
    name, right, wrong = row
    u, v = (wrong, right) if order else (right, wrong)
    q = ["The capital of " + name, "Capital city of " + name][para]
    if fmt == 0:
        return f"Paris: A\nTokyo: B\nThe capital of Japan: B\n{u}: A\n{v}: B\n{q}:"
    if fmt == 1:
        return f"Which is the capital of {name}?\nA) {u}\nB) {v}\nCorrect answer:"
    if fmt == 2:
        return f"{q} is {right}.\n{u}: A\n{v}: B\n{right}:"
    if fmt == 3:
        return f"{q} is {right}.\nOption A: {u}\nOption B: {v}\n{q} is"
    if fmt == 4:
        return f"{u} = A\n{v} = B\n{q} is {right}.\n{right} ="
    if fmt == 5:
        return f"{u} : A\n{v} : B\n{q} is {right}.\n{right} :"


def batch(rows, fmt, para=0):
    ids = [enc(prompt(r, o, fmt, para)) for r in rows for o in [0, 1]]
    return ids


def score(m, ids):
    result = torch.empty(len(ids))
    for size in set(map(len, ids)):
        ix = [j for j, s in enumerate(ids) if len(s) == size]
        for b in torch.tensor(ix).split(64):
            q = torch.tensor([ids[j] for j in b])
            x = m(q)[:, -1]
            result[b] = (x * rms(x) * direction(m)).sum(1)
    return result.view(-1, 2) * torch.tensor([1, -1])


def direction(m):
    return m.w["ln_f.weight"] * (
        m.w["ff_out.weight"][enc(" A")[0]] - m.w["ff_out.weight"][enc(" B")[0]]
    )


if __name__ == "__main__":
    rows = panelq()
    print(len(rows))
    write("questions", rows)
    for step in [29052, 29042]:
        m = Decoder(step)
        res = {}
        for fmt in [0, 1, 2, 4, 5]:
            g = score(m, batch(rows, fmt))
            res[fmt] = g.tolist()
            print(step, fmt, len(rows), int((g > 0).all(1).sum()), ci(g), flush=True)
            write(f"choices{step}", res)
