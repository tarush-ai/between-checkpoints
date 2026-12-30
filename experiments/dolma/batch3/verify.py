from common import *
from vector import lists
from people import N

targets = "M013 M017 M020 M023 M024 M025 M027 M028 M029 M030".split()
for r in csv.DictReader((HERE / "sources.csv").open()):
    if set(r["ids"].split()) & set(targets):
        k = r["source"].split("/")[-1]
        assert digest(cache.parent / "m-registry" / (k + ".txt")) == r["text_sha256"]
hosts = load("sites")
prior = {
    r[1] for r in load_legacy() + load("../batch1/sites") + load("../batch2/sites")
}
for f in ["splits", "holdout", "replacement"]:
    for r in csv.DictReader((HERE / (f + ".csv")).open()):
        prior.add(r.get("site", r.get("site_sha256")))
assert len({r[1] for r in hosts} - prior) == 2048
assert len(hosts) == len(fresh()) == 2048
for row, a in zip(hosts, fresh()):
    assert row[2] == hashlib.sha256(a[:64].numpy().astype("<i4").tobytes()).hexdigest()
assert len(set(lists.flatten())) == 2400
assert set(N.flatten()).isdisjoint(np.array(load("slotfix_lock")[1]).flatten())
assert len(load("final_lock")[1]) == 104
assert set(load("final_lock")[1]).isdisjoint(load("fix_lock")[-1] + load("../nouns"))
loc = load("locations")
assert sorted(loc) == targets
assert loc["M013"][:2] == [154, 257] and loc["M017"] == [[13, 727], [15, 1507]]
assert loc["M020"] == [14, 2, 576] and loc["M023"] == [[12, 9]]
assert list(map(len, loc["M024"])) == [60, 20, 20] and loc["M025"] == [1, 1, 1.5]
assert loc["M027"] == [[7, 455], [13, 386]] and loc["M030"] == 11
for st in [29052, 29042]:

    def get(k):
        return load(k + str(st))

    def pos(row, keys):
        assert all(row[k][1] > 0 for k in keys)

    for row in get("final"):
        assert row["z"][0] > 2 and row["z"][1] < 1
        for k in [0, 5, 6]:
            pos(row["ci"][k], [0, 1])
    for r in get("grammar")["morph"][1] + sum(get("number"), []):
        assert r[1][1] > 0 and r[3] < 0.05
    z = get("sink")
    assert len(z["data"]) == 256
    np.testing.assert_allclose(z["ci"], ci(z["data"]), atol=1e-6)
    pos(z["ci"], [3, 4])
    assert max(z["ci"][k][2] for k in [8, 9]) < 0
    assert get("routing")[0]["gap"][0][2] < 0
    for row, edge in zip(get("routing")[1:], get("edges")):
        for k in ["gap", "control", "excess", "loss"]:
            pos(row[k], [0, 1])
        assert all(v[2] < 0 for v in row["swap"])
        pos(edge["cost"][2], [0, 1])
    for j, row in enumerate(get("transfer")):
        assert len(row["raw"]) == 128
        pos(row["ci"], [2, 8, 9, 10, 11, 13])
        pos(get("shuffle")[j], [3, 4])
        assert get("randomfv")[j]["gain"][1] > 0
    assert len(get("weighted")["raw"]) == 288
    pos(get("weighted")["sim"], range(12, 22))
    for k in ["sound", "natural"]:
        assert get(k)["advantage"][1] > 0
    for r in get("sound")["by_spelling"]:
        for key in ["hosts", "words"]:
            pos(r[key], [0, 3, 4])
    assert len(loc["M028"]) == 40
    for row in loc["M028"]:
        a, b = row["fact"]
        for key, pairs in [
            ("us", [p[:2] for p in load("facts_lock")["chains"]]),
            ("world", load("facts_lock")["geo"]),
        ]:
            if [a, b] in pairs:
                assert all(r[pairs.index([a, b])] for r in get("recall")[key][:2])
                break
        else:
            raise AssertionError(a)
    for r in [get("specific")["ci"], get("travel")["ci"], get("audit")["correct_only"]]:
        pos(r, [1, 4, 5])
        assert r[3][2] < 0.1
    assert not np.array(get("hops"))[0].any()
    assert np.array(get("bridges")).any(2).all(1).sum() == 1
    for row in get("slotfix"):
        assert len(row["raw"]) == 40
        assert min(row["ci"][k][1] for k in [0, 1, 2]) > 0.75
        pos(row["ci"], [4, 7, 8, 11, 12])
    print(st, "checked", targets, "including M029 prerequisite failure")
