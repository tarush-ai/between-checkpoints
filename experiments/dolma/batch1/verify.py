"""Check paired decisions against saved results without model inference."""

from common import *
from scipy.stats import binomtest

assert len({r[1] for r in json.loads((D / "sites.json").read_text())}) == 1024
sites = json.loads((D / "sites.json").read_text())
assert all(
    hashlib.sha256(a[:64].tobytes()).hexdigest() == r[2]
    for a, r in zip(np.load(D / "fresh.npy"), sites, strict=True)
)
groups = []
for step in [29052, 29042]:

    def read(k):
        return json.loads((D / f"{k}{step}.json").read_text())

    a = read("lex")
    assert min(t["lower"] for t in a["the 0.443"].values()) > 0.90
    assert all(r["wins"] == 128 for r in read("frequency").values())
    assert all(a["previous"][key]["p"] < 0.001 for key in ["paired", "natural"])
    assert all(
        read("position")[mode]["6.1198"]["corr"] > 0.8
        and read("position")[mode]["6.1198"]["contrast"][1] > 0
        for mode in ["natural", "first", "eos", "period", "random"]
    )
    assert read("position")["shift"]["6.1198"]["delta_max"] < 1e-4
    x = read("induction")
    assert all(
        x[k][1] > 0
        for k in [
            "competence",
            "advantage2",
            "advantage3",
            "8.5_direct",
            "8.5_loss",
            "8.5_match",
            "8.5_interaction",
            "8.5_excess",
            "8.5_vs_control",
        ]
    )
    assert read("sensitivity")["induction"][-1][1] > 0
    rows = list(csv.DictReader((D / f"heads{step}.csv").open()))
    assert len(rows) == 192 * 6
    groups.append(
        [
            (j // 12, j % 12)
            for j in range(192)
            if all(int(r["fresh_hits_128"]) > 64 for r in rows[j::192])
        ]
    )
    assert (7, 5) in groups[-1]
    a = read("spikes")["spike"]
    assert a["event"][1] > 0.01 and a["kl"][1] > 0
    assert [j for j, r in read("channels").items() if r["n"] > 0] == [
        "315",
        "14",
        "367",
    ]
    g = read("agreement")["test"]
    for key in ["base", "control", "complement"]:
        assert np.array(g[key]["by_distractor"])[:, :, 1].min() > 0
    assert np.array(g["swap"]["by_distractor"])[:, :, 2].max() < 0
    assert np.array(read("live")["test"]["group"]["cells"])[:, :, :, 2].max() < 0
    for j in ["445", "881"]:
        r = read("repair")[j]
        assert (
            r["actual"]["overlap"][1] > 0.9
            and r["actual"]["total"][1] > 0
            and r["actual"]["half_minus_fixed"][1] > 0
        )
        assert min(r["excess"][k][1] for k in ["mediated", "overlap"]) > 0
    for j in ["years288", "years143", "digits281", "digits143"]:
        r = read("classes")[j]
        assert (
            r["members"] > 0.5
            and r["oriented_excess"][1] > 0
            and np.prod(r["intact_minus_zero"][1:]) > 0
        )
    print(step, "all ten checks passed")
assert groups[0] == groups[1]
write("recurring_heads", groups[0])
