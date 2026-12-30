from dev import *
import ast, re


def audit():
    source = []
    for row in csv.DictReader((HERE / "sources.csv").open()):
        if set(row["ids"].split()) & set(
            "M031 M032 M033 M035 M036 M037 M038 M039 M040 M041".split()
        ):
            key = row["source"].split("/")[-1]
            assert (
                digest(cache.parent / "papers" / ("paper-" + key + ".txt"))
                == row["text_sha256"]
            )
            source.append(key)
    assert len(source) == 8
    legacy = load_legacy() + sum(
        [
            load("../" + b + "/sites")
            for b in ["batch1", "batch2", "batch3", "batch3/superseded"]
        ],
        [],
    )
    hosts = {r[1] for r in legacy}
    prefix = {r[2] for r in legacy if len(r) > 2}
    for f in ["splits", "holdout", "replacement"]:
        for r in csv.DictReader((HERE / (f + ".csv")).open()):
            hosts.add(r.get("site", r.get("site_sha256")))
    for f in ["panel", "holdout", "replacement"]:
        prefix.update(
            hashlib.sha256(a[:64].astype("<i4").tobytes()).hexdigest()
            for a in np.load(cache / (f + ".npy"))
        )
    print(len(hosts), "prior hosts")
    for name, f in [("sites", "fresh"), ("reserve", "reserve")]:
        rows = read(name)
        x = np.load(D / (f + ".npy"))
        assert len(x) == len(rows)
        for (_, site, h), a in zip(rows, x):
            assert (
                site not in hosts
                and h not in prefix
                and hashlib.sha256(a[:64].astype("<i4").tobytes()).hexdigest() == h
            )
            hosts.add(site)
            prefix.add(h)

    # Literal template audit, including superseded code and JSON strings.
    def norm(s):
        return re.sub(r"\s+", " ", re.sub(r"\{[^{}]*\}", "{}", s.lower())).strip()

    def literals(p):
        if p.suffix == ".py":
            for a in ast.walk(ast.parse(p.read_text())):
                if isinstance(a, ast.Constant) and isinstance(a.value, str):
                    yield a.value
                if isinstance(a, ast.JoinedStr):
                    yield "".join(
                        b.value if isinstance(b, ast.Constant) else "{}"
                        for b in a.values
                    )
        else:
            for s in re.findall(r'"([^"\n]{12,300})"', p.read_text()):
                yield s

    prior = set()
    for b in [
        HERE,
        HERE / "batch1",
        HERE / "batch2",
        HERE / "batch3",
        HERE / "batch3/superseded",
    ]:
        for path in [*b.glob("*.py"), *b.glob("*.json")]:
            prior.update(norm(s) for s in literals(path) if " " in s)
    current = {
        norm(s)
        for f in [
            "dev",
            "reference",
            "people4",
            "repair_ref",
            "arithmetic",
            "geometry",
            "donor",
        ]
        for s in literals(D / (f + ".py"))
        if len(s) >= 12 and " " in s
    }
    print("literal overlaps", current & prior)
    assert not current & prior
    for t in ["boxes", "things", "people"]:
        lock = read(t + ("Lock" if t == "people" else "lock"))
        assert len(set(sum(lock["pairs"], []))) == 2 * len(lock["pairs"])
        for a, b in lock["heads"].values():
            assert len(set(a + b)) == 8
    print("source, host, panel, template and distinct-head checks passed")


if __name__ == "__main__":
    audit()
    if "audit" in sys.argv:
        sys.exit()
    assert len(grid) == len(set(steps[i]["weight_sha256"] for i in grid)) == 26
    for i in grid:
        assert (
            digest(cache / steps[i]["revision"] / "model.safetensors")
            == steps[i]["weight_sha256"]
        )
        a = read("state" + str(i))
        assert len(a["agree"]["order"]) == 192 and set(["83", "101"]) <= set(
            a["ind"]["heads"]
        )
        assert np.load(D / f"loss{i}.npy").shape == (192, 3)
        for f in [0, 1]:
            assert np.load(D / f"features{f}_{i}.npz")["acc"].shape == (36, 80)
    for step in [29052, 29042]:
        for key in [
            "geometry",
            "boxes",
            "people",
            "things",
            "divConfirm",
            "donor",
            "div",
            "mul",
            "bind0",
            "bind1",
            "bind2",
            "plural0",
            "plural1",
        ]:
            read(key + str(step))
        a = read("donor" + str(step))
        assert all(a[str(k)][j][1] > 0 for j in [3, 4] for k in [0, 1])
        assert a["native"][0][1] > 0 and a["native"][1][2] < 0
    assert len(read("development")) == 26
    print("All 26 distinct weights and measurement panels verified.")
    for doc in ["README.md", "repair.md", "protocol.md"]:
        for target in re.findall(r"\]\(([^)]+)\)", (D / doc).read_text()):
            assert (D / target.split("#")[0]).exists(), target
    assert (D / "README.md").read_text().count("| [M") == 10
    for step in ["29052", "29042"]:
        assert read("boxes" + step)["0"]["base"][2][2] < 0
        assert read("people" + step)["base"][3][2] < 0
        div = read("divConfirm" + step)
        assert div["n"] == 787 and div["byDivisor"][1] > 0 and div["excess"][1] > 0
        assert read("divMore")[step]["paired"][1] > 0
        assert read("geometry" + step)["15"]["excess"][2][1] < 0
        assert read("comparisons")["8750-" + step]["shrink"] == [0.0, 0.0, 0.0]
        for k in ["8750", step]:
            assert read("bounds")[k][1][1] > 0 > read("bounds")[k][2][2]
            assert read("development")[k]["error"][1][2] > 0.2
    pairs = np.array(read("divConfirmPairs"))
    assert len(np.unique(pairs.reshape(-1, 3), axis=0)) == 2 * len(pairs)
    assert np.all(pairs[:, 0, 1] % 10 == 0) and np.all(pairs[:, 1, 1] % 10 != 0)
    assert np.all(pairs[:, 0, 2] == pairs[:, 1, 2]) and np.all(
        pairs[:, :, 0] // pairs[:, :, 1] == pairs[:, :, 2]
    )
    assert not set(map(tuple, pairs.reshape(-1, 3))) & set(
        map(tuple, read("divMore")["hits"] + read("divMoreLock")["hits"])
    )
    for j in [0, 1]:
        assert np.all(
            np.floor(np.log10(pairs[:, 0, j])) == np.floor(np.log10(pairs[:, 1, j]))
        )
    assert read("events")["copy"] == read("context")["window"] == [0, 1250]
    assert read("events")["loss"] == [1250, 2500]
    assert read("events")["0.8"][:3] == [[1250, 2500], [0, 1250], [21250, 22500]]
    assert read("comparisons")["7500-8750"]["fall"] == ["186"]
    assert read("comparisons")["7500-8750"]["rise"] == ["151"]
    live = read("live4")["diff"]["7500-8750"]
    assert live[0][1] > 0 > live[1][2]
    assert sum(x["competent"] for x in read("development").values()) == 21
    assert all(
        x["size"][0] == 4 for x in read("development").values() if x["competent"]
    )
    for f in ["0", "1"]:
        assert read("matched" + f)["onset"]["adjustedP"] > 0.05
        assert read("alignment" + f)["delayP"] == 1
    assert len(read("locations")["div"]) == 16
    print("All ten verdict checks and local evidence links passed.")
