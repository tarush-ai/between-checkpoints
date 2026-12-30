from base import *


def heads(items):
    return [divmod(j, 12) for j in items]


out = {}
for name in ["boxeslock", "peopleLock", "thingslock"]:
    out[name] = {k: [heads(z) for z in v] for k, v in read(name)["heads"].items()}
for op in ["div", "sub", "mul"]:
    out[op] = [divmod(j, 1536) for j in read(op + "MoreLock")["choice"][2]]
out["geometry"] = {k: read("geometry_lock")[k] for k in ["line", "count"]}
for s in read("development"):
    a = read("state" + s)
    out[s] = dict(
        agreement=heads(a["agree"]["order"][:4]),
        induction=heads([a["ind"]["win"]]),
        passing=heads(list(map(int, read("development")[s]["copy"]))),
    )
write("locations", out)
