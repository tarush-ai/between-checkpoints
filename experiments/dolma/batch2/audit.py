from base import *
import re
from scipy.stats import binomtest


def read(n):
    return json.loads((D / (n + ".json")).read_text())


def bounds(y, n):
    return list(binomtest(int(y), n).proportion_ci())


maps = {}
for label, values in [
    ("support", read("subset_choices")["units"]),
    ("flip_pool", read("subset_choices")["candidates"]),
    ("vote_a", read("vote_repair_choices")["alternatives"][0]),
    ("vote_b", read("vote_repair_choices")["alternatives"][1]),
    ("vote_background", read("vote_repair_choices")["bg"]),
]:
    maps[label] = [divmod(u, 1536) for u in values]
write("locations", maps)
print(maps["support"], maps["flip_pool"][:2], maps["vote_a"], maps["vote_b"])
# Independent natural lexical readback. Blind rubric can be scored directly on text.
roles = read("role_choices")
data = fresh()[1792:2304, :64]
for step in [29052, 29042]:
    result = {}
    s = str(step)
    m = Decoder(step)
    ids = []
    for batch in data.split(16):

        def hook(i, old, x, p, *args):
            if i == 1:
                a = p[:, 2:, 1329]
                ids.append(
                    batch.gather(1, 2 + torch.stack([a.argmax(1), a.argmin(1)], 1))
                )

        m(batch, hook)
    t = torch.cat(ids)
    from collections import Counter

    result["pole_tokens"] = []
    for j, r in enumerate(read("poles" + s)["1.1329"]):
        words = Counter(vocab[k].strip().lower() for k in t[r["hosts"], j])
        assert all(k in roles["rules"][r["role"]].split() for k in words)
        result["pole_tokens"].append(words)
    # Avoid counting a gold number anywhere in a sequence of answers.
    cohorts = [read("gsm" + s + "-0"), read("gsm" + s + "-1"), read("worked" + s)]
    result["gsm"] = []
    for rows in cohorts:
        parsed = [re.findall(r"####\s*([-\d,]+)", r["text"]) for r in rows]
        score = [len(a) == 1 and a[0] == r["gold"] for r, a in zip(rows, parsed)]
        result["gsm"].append(
            dict(
                n=len(rows),
                max_length=max(r["length"] for r in rows),
                strict=sum(score),
                long=[
                    (j, r["stop"], len(parsed[j]))
                    for j, r in enumerate(rows)
                    if r["length"] > 1000
                ],
                eligible=sum(
                    b and r["length"] > 1000 and r["stop"] != "loop"
                    for b, r in zip(score, rows)
                ),
            )
        )
    assert not any(r["eligible"] for r in result["gsm"])
    # Validate every minimal set and disjoint pair from the complete outcome tables.
    for k in ["ranked", "random"]:
        y = np.load(k + s + ".npy")
        assert y.shape == (4096, 2)
        for j, z in enumerate(y.T):
            v = read("subset" + s)[k][j]
            a = z < -1e-4
            minimal = []
            for i in np.where(a)[0]:
                h = (int(i) - 1) & int(i)
                while h and not a[h]:
                    h = (h - 1) & int(i)
                if not h:
                    minimal.append(int(i))
            assert minimal == v["minimal"]
            assert (
                sum(not (i & j) for i in minimal for j in minimal if i < j)
                == v["disjoint"]
            )
        if k == "ranked":
            result["anchor"] = y[[0, 1, 2]].tolist()
    a = read("transfer" + s)
    result["flip"] = {
        j: bounds(z["singleranked"]["count"], z["eligible"]) for j, z in a.items()
    }
    result["same_questions"] = len(
        set(a["0"]["singleranked"]["indices"]) & set(a["1"]["singleranked"]["indices"])
    )
    print(s, result, flush=True)
    write("audit" + s, result)
