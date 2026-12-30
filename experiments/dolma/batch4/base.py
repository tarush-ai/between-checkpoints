from common import *

D = Path(__file__).resolve().parent


def write(name, data):
    (D / (name + ".json")).write_text(
        json.dumps(data, indent=1, default=lambda v: v.tolist())
    )


def read(name):
    return json.loads((D / (name + ".json")).read_text())


def group(x):
    return x.reshape(-1, 2, 2, 2).float().mean((1, 2, 3))


if __name__ == "__main__":
    import gzip
    from urllib.parse import urlsplit

    assert (
        digest(cache / "c4.gz")
        == json.loads((HERE / "inputs.json").read_text())["sha256"]
    )
    seen = set()
    for f in ["splits", "holdout", "replacement"]:
        for r in csv.DictReader((HERE / (f + ".csv")).open()):
            seen.add(r.get("site", r.get("site_sha256")))
    hashes = {
        hashlib.sha256(a[:64].astype("<i4").tobytes()).hexdigest()
        for f in ["panel", "holdout", "replacement"]
        for a in np.load(cache / (f + ".npy"))
    }
    for _, site, h in sum(
        [
            json.loads((HERE / b / "sites.json").read_text())
            for b in ["batch1", "batch2", "batch3", "batch3/superseded"]
        ],
        [],
    ):
        seen.add(site)
        hashes.add(h)
    seen.update(r[1] for r in load_legacy())
    rows = []
    ids = []
    for i, line in enumerate(gzip.open(cache / "c4.gz")):
        x = json.loads(line)
        host = urlsplit(x["url"]).hostname
        if not host:
            continue
        site = hashlib.sha256(host.encode()).hexdigest()
        if site in seen:
            continue
        a = enc(x["text"])[:512]
        if len(a) < 512:
            continue
        h = hashlib.sha256(np.array(a[:64], "<i4").tobytes()).hexdigest()
        if h in hashes:
            continue
        hashes.add(h)
        seen.add(site)
        rows.append([i, site, h])
        ids.append(a)
        if len(ids) == 256:
            break
    print(len(ids))
    assert len(ids) == 256
    np.save(D / "fresh.npy", np.array(ids, "<i4"))
    write("sites", rows)
