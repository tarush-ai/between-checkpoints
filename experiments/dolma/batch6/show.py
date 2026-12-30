import json, numpy as np
from scipy.stats import beta


def load(f):
    return json.load(open(f + ".json"))


def pretty(a):
    return np.array(a).round(4).tolist()


for id in ["M062", "M063", "M064"]:
    for r, o in enumerate(load(id)["rounds"]):
        print(id, r)
        for k, a in o["means"].items():
            if k.startswith("strict") or k in (
                "gap",
                "other",
                "overlift",
                "mass",
                "correct_mass",
            ):
                continue
            print(k, pretty(a[2]), pretty(a[-2]), pretty(o["end"][k]))
        if id == "M063":
            print(o["subclasses"])
        if id == "M064":
            print("plateaus", o["plateaus"][:1], "weak n", len(o["weak"]))
print("exact upper zero/32", 1 - 0.025 ** (1 / 32))
for k, v in load("M065").items():
    print(
        k, [(m, round(q["minacc"], 3), len(q["pairs"])) for m, q in v["search"].items()]
    )
for r, v in enumerate(load("peak_checks")):
    print(
        r,
        "band",
        load("energy_ci")[f"{r}_11"]["simultaneous_half_width"],
        "count",
        len(v["events"]),
    )
    for q in sorted(
        v["events"], key=lambda q: min(q["height"] + q["paired"]), reverse=True
    )[:2]:
        print(q)
for id in ["M066", "M069"]:
    a = load(id)
    if id == "M066":
        for j in [0, 1, -2, -1]:
            v = a[j]["rounds"][0]
            print(
                id,
                a[j]["step"],
                pretty(v["pr"]),
                pretty(v["delta"]),
                pretty(v["tv"]),
                pretty(v["excess"]),
            )
        print("reserve", a[-1]["rounds"][1]["delta"])
        print(load("head_checks")[-1])
    else:
        for j in [0, 1, 2, -2, -1]:
            print(
                id,
                a[j]["step"],
                a[j]["counts"],
                [pretty(x["rounds"][0]["relative"][2]) for x in a[j]["edges"]],
            )
        for j in [1, -1]:
            print(
                "caliper",
                [
                    (x["active"], x["kept"], pretty(x["relative"][2]))
                    for x in load("path_checks")[j]["fixed"]
                ],
            )
for v in load("plateaus"):
    print("plateau", v[:1])
