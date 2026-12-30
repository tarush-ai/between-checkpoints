from base import *
import gzip, ast, re
from urllib.parse import urlsplit

D = Path(__file__).resolve().parent


def save(name, obj):
    (D / (name + ".json")).write_text(
        json.dumps(obj, indent=1, allow_nan=False, default=lambda x: x.tolist())
    )


def get(name):
    return json.loads((D / (name + ".json")).read_text())


def sha(x):
    return hashlib.sha256(x).hexdigest()


def make():
    sources = {}
    for r in csv.DictReader((HERE / "sources.csv").open()):
        if set(r["ids"].split()) & set("M062 M063 M064 M065 M066 M069".split()):
            k = r["source"].split("/")[-1]
            assert (
                digest(cache.parent / "papers" / ("paper-" + k + ".txt"))
                == r["text_sha256"]
            )
            if r["repository"]:
                assert (
                    json.loads((cache / "sources" / k / "tree.json").read_text())["sha"]
                    == r["revision"]
                )
            sources[k] = r["text_sha256"]
    assert len(sources) == 6
    assert digest(cache / "c4.gz") == get("../inputs")["sha256"]
    old = (
        load_legacy()
        + sum(
            [
                get("../" + b + "/sites")
                for b in ["batch1", "batch2", "batch3", "batch3/superseded", "batch4"]
            ],
            [],
        )
        + get("../batch4/reserve")
        + get("../batch5/sites")
        + get("../batch5/extra_sites")
    )
    hosts = {r[1] for r in old}
    hashes = {r[2] for r in old if len(r) > 2}
    for f in ["splits", "holdout", "replacement"]:
        for r in csv.DictReader((HERE / (f + ".csv")).open()):
            hosts.add(r.get("site", r.get("site_sha256")))
    for f in ["panel", "holdout", "replacement"]:
        hashes.update(
            sha(a[:64].astype("<i4").tobytes()) for a in np.load(cache / (f + ".npy"))
        )
    legacy = {r[0] for r in old if len(r) == 2}
    rows = []
    X = []
    for j, line in enumerate(gzip.open(cache / "c4.gz")):
        z = json.loads(line)
        host = urlsplit(z["url"]).hostname
        if not host:
            continue
        site = sha(host.encode())
        if site in hosts and j not in legacy:
            continue
        a = enc(z["text"])[:64]
        if len(a) < 64:
            continue
        h = sha(np.array(a, "<i4").tobytes())
        if j in legacy:
            hashes.add(h)
            continue
        if h in hashes:
            continue
        hosts.add(site)
        hashes.add(h)
        rows.append([j, site, h])
        X.append(a)
        if len(rows) == 576:
            break
    print(len(rows), len(hosts))
    assert len(rows) == 576
    save("sources", sources)
    save("sites", rows)
    np.save("panel.npy", np.array(X, "<i4"))


if __name__ == "__main__":
    make()
