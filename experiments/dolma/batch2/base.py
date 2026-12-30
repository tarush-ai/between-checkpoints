from decoder import *
from tokenizers import Tokenizer
from scipy.stats import t as student

torch.set_grad_enabled(False)
D = Path(__file__).resolve().parent
raw = cache / "verified"
vocab = json.loads((cache / "vocab.json").read_text())
tok = Tokenizer.from_file(str(cache / steps[29052]["revision"] / "tokenizer.json"))


def enc(s):
    return tok.encode(s, add_special_tokens=False).ids


def ci(x, alpha=0.05):
    x = np.asarray(x, dtype=float)
    n = len(x)
    a = x.mean(0)
    d = student.ppf(1 - alpha / 2, n - 1) * x.std(0, ddof=1) / np.sqrt(n)
    return np.round(np.stack([a, a - d, a + d], -1), 7).tolist()


def write(name, data):
    (D / (name + ".json")).write_text(json.dumps(data, indent=1, ensure_ascii=False))


def fresh():
    return torch.tensor(np.load(D / "fresh.npy"), dtype=torch.long)


def mlp(m, i, h):
    u, g = F.linear(h * rms(h) * m.layer(i, "ff_norm"), m.layer(i, "ff_proj")).chunk(
        2, -1
    )
    return h + F.linear(u * F.silu(g), m.layer(i, "ff_out"))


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
    for _, site, h in json.loads((HERE / "batch1/sites.json").read_text()):
        seen.add(site)
        hashes.add(h)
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
        a = enc(x["text"])[:128]
        if len(a) < 128:
            continue
        h = hashlib.sha256(np.array(a[:64], "<i4").tobytes()).hexdigest()
        if h in hashes:
            continue
        hashes.add(h)
        seen.add(site)
        rows.append([i, site, h])
        ids.append(a)
        if len(ids) == 3072:
            break
    print(len(ids))
    assert len(ids) == 3072
    np.save(D / "fresh.npy", np.array(ids, "<i4"))
    write("sites", rows)
