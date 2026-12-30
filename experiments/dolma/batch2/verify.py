"""Verify the evidence and scope of the ten decisions from saved results."""

import json, hashlib
from pathlib import Path
from math import isfinite

D = Path(__file__).resolve().parent


def read(k):
    return json.loads((D / f"{k}.json").read_text())


hosts = {r[1] for r in read("sites")}
assert len(hosts) == 3072 and not hosts.intersection(
    r[1] for r in read("../batch1/sites")
)
assert len(set(r[1] for r in read("natural_hosts")) - hosts) == 192
assert len(read("group_choices")["units"]) == 61
A, B = read("vote_repair_choices")["alternatives"]
assert not set(A) & set(B)
assert read("alternative") == {"pair": [1, 2], "qualified": True}
for step in ["29052", "29042"]:

    def get(n):
        return read(n + step)

    for pole in get("poles")["1.1329"]:
        assert (
            pole["precision"] == 1
            and pole["matched"] < 0.05
            and min(pole["bounds"][0]) > 0
        )
    for r in get("modes").values():
        assert r["same_sign"] == 1
        for key in ["up", "reader", "removal"]:
            assert r[key]["accuracy"][1] > 0.5 and r[key]["gain"][1] > 0
    curve = get("curve")
    assert min(r[1] for r in curve["clean"]) > 0 and curve["gap"][1] > 0
    sizes = [k for k in curve if k.isdigit()]
    assert len(sizes) == 17
    for k in sizes:
        f, c = curve[k]["f"], curve[k]["c"]
        assert f[1] > 1.10 or f[2] < 0.90 or c[1] > 0.10 or c[2] < -0.10
    for name in ["community", "natural"]:
        v = get(name)
        assert v["hits"][0] >= 10 and v["excess"][1] > 0 and max(v["hits"][1:]) == 0
    v = get("vote_repair")
    assert max(z[2] for z in v["loss"][1:3]) < 0.2 and min(z[1] for z in v["adv"]) > 0
    v = get("substitute")
    assert v["vs_random"][1] > 0 and v["excess"][1] > 0 and max(v["single"]) < 0.25
    r = get("subset")
    for j in ["0", "1"]:
        z = r[j]
        assert z["zero"][1] > z["random"][2] and min(a[1] for a in z["order"]) > 0
        assert (
            max(abs(v) for key in ["same", "opposite", "mean"] for v in z[key])
            < 0.10 * z["clean"][0]
        )
        alt = get("transfer")[j]
        assert alt["single_excess"][1] > 0 and alt["singleranked"]["orders"][1] == 0
    assert r["ranked"][0]["disjoint"] > 0 and max(y["flips"] for y in r["random"]) == 0
    for v, k in [(get("fixed_domains")["1"], "0-16"), (get("expanded"), "0")]:
        assert v["n"] >= 20 and min(a[1] for a in v[k][3:]) > 0 and v[k][2][0] == 0
    assert sum(v["eligible"] for v in get("audit")["gsm"]) == 0
    assert max(get("axes")["max_logit_errors"]) < 0.003
    for fam in ["perceptual", "wug"]:
        assert min(a[1] for a in get(fam)["summary"][3:]) > 0
    print(
        step,
        "8 scoped positives, one grid exclusion and one failed prerequisite verified",
    )
for k, h in read("input_hashes").items():
    p = D / "inputs" / k
    if p.exists():
        assert hashlib.sha256(p.read_bytes()).hexdigest() == h
