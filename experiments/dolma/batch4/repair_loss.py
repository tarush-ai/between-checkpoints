from dev import *


# Reserve additional long documents. Use a paired context truncation control to
# remove local content difficulty, while retaining the early vs late estimand.
def make():
    import gzip
    from urllib.parse import urlsplit

    seen = {
        r[1]
        for r in read("sites")
        + load_legacy()
        + sum(
            [
                load("../" + s + "/sites")
                for s in ["batch1", "batch2", "batch3", "batch3/superseded"]
            ],
            [],
        )
    }
    hashes = {
        r[2]
        for r in read("sites")
        + sum(
            [
                load("../" + s + "/sites")
                for s in ["batch1", "batch2", "batch3", "batch3/superseded"]
            ],
            [],
        )
    }
    for s in ["panel", "holdout", "replacement"]:
        hashes.update(
            hashlib.sha256(a[:64].astype("<i4").tobytes()).hexdigest()
            for a in np.load(cache / (s + ".npy"))
        )
    for s in ["splits", "holdout", "replacement"]:
        for row in csv.DictReader((HERE / (s + ".csv")).open()):
            seen.add(row.get("site", row.get("site_sha256")))
    sites = []
    panel = []
    for j, line in enumerate(gzip.open(cache / "c4.gz")):
        a = json.loads(line)
        host = urlsplit(a["url"]).hostname
        if not host:
            continue
        site = hashlib.sha256(host.encode()).hexdigest()
        if site in seen:
            continue
        x = np.array(enc(a["text"])[:512], "<i4")
        h = hashlib.sha256(x[:64].tobytes()).hexdigest()
        if h in hashes or len(x) < 512:
            continue
        hashes.add(h)
        seen.add(site)
        sites.append([j, site, h])
        panel.append(x)
        if len(panel) == 192:
            break
    assert len(panel) == 192
    np.save(D / "reserve.npy", np.stack(panel))
    write("reserve", sites)


def measure(m):
    out = []
    for b in torch.tensor(np.load(D / "reserve.npy"), dtype=torch.long).split(4):
        ix = torch.arange(33, 62)
        y = m(b)
        short = m(b[:, 450:])

        def loss(x, t):
            return F.cross_entropy(
                m.logits(x).flatten(0, 1), t.flatten(), reduction="none"
            ).view(len(b), -1)

        e = loss(y[:, ix - 1], b[:, ix])
        l = loss(y[:, ix + 449], b[:, ix + 450])
        s = loss(short[:, ix - 1], b[:, ix + 450])
        out.append(
            torch.stack([(e - l).mean(1), (s - l).mean(1), e[:, 16] - l[:, 16]], 1)
        )
    return torch.cat(out).numpy()


if __name__ == "__main__":
    if not (D / "reserve.npy").exists():
        make()
    if replay_all:
        for i in grid:
            np.save(D / f"loss{i}.npy", measure(Decoder(i)))
        sys.exit()
    while True:
        missing = [i for i in grid if not (D / f"loss{i}.npy").exists()]
        if not missing:
            break
        ready = [
            i
            for i in missing
            if (cache / steps[i]["revision"] / "model.safetensors").exists()
        ]
        if not ready:
            time.sleep(15)
            continue
        i = ready[0]
        a = measure(Decoder(i))
        np.save(D / f"loss{i}.npy", a)
        print(i, ci(a), flush=True)
