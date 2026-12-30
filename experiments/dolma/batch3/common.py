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


def load_legacy():
    return json.loads((HERE / "batch2/natural_hosts.json").read_text()) + json.loads(
        (D / "superseded/sites.json").read_text()
    )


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
            for b in ["batch1", "batch2"]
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
        if len(ids) == 2048:
            break
    print(len(ids))
    assert len(ids) == 2048
    np.save(D / "fresh.npy", np.array(ids, "<i4"))
    write("sites", rows)


def load(name):
    return json.loads((D / (name + ".json")).read_text())


def ids(prompts):
    a = [enc(s) for s in prompts]
    return torch.tensor(
        [s + [1] * (max(map(len, a)) - len(s)) for s in a]
    ), torch.tensor([len(s) - 1 for s in a])


def last(m, prompts, hook=None):
    x, t = ids(prompts)
    return m(x, hook)[torch.arange(len(t)), t]


def token(s):
    a = enc(" " + s)
    assert len(a) == 1, s
    return a[0]


def one(s):
    return len(enc(" " + s)) == 1


def stats(x, alpha=0.05):
    return ci(torch.as_tensor(x).float().cpu().numpy(), alpha)


def names():
    a = """Alice Bob Charlie David Michael Sarah Emily Jessica John Mary James Elizabeth Robert Linda William Susan Richard Lisa Joseph Karen Thomas Nancy Daniel Betty Paul Sandra Mark Helen George Laura Steven Anna Andrew Emma Peter Jane Jack Lucy Sam Sally Tom Kate Harry Rose Jim Amy Michael Brian Eric Chris Alex Kevin Jason Ryan Matt Luke Adam Simon Ben Frank Tony Tim Steve Alan Patrick Scott Martin Philip Henry Charles Edward Louis Arthur Carl Max Nick Matt Joe Mike Bill Dave Dan Jake Jake Fred Lily Rachel Julia Maria Angela Jennifer Michelle Margaret Barbara Carol Diana Rebecca Grace Claire Anne Victoria Catherine Susan Kelly Taylor Nicole Amanda Julie Christine Amy Megan Isabel Sophia Olivia Hannah Samantha Natalie Sarah Wendy Janet Joan Donna Martha Lisa Angela Sharon Linda Tina Susan Ruth Jean Janet Rose Julie Laura Christine Ellen Gloria Nina Eva Linda Bella Vera Maria Ann Lucy Adam Jacob Josh Nathan Jordan Brandon Samuel Martin Aaron Paul Patrick Alex Bruce Walter Roger Dennis Albert Oliver Simon Ian Nathaniel Carl Douglas Gary Charles Robert David Henry Alexander Chris Jonathan Jeremy Jason Andrew Peter Richard Jacob Matt Kevin Noah Thomas Eric Alan Jack Larry Terry Jerry Justin Alan Benjamin Tyler Sean Tony Daniel Billy Fred Kevin Carl Victor Edward Oscar Raymond Benjamin Stephen Christian Arthur Kyle Austin Gary Wayne Louis Luke Matthew George Adam James Maria Maggie Harold Grace Edward Joe Linda Annie Betty Melissa Amy Frank Dave Joe Rob Ralph Ray Will Ted Dale Paul Greg Ron Ken Jim Jay Sue Tom Tim Pat Ben Chris Robin Brian Kate Sam Chris Donna Martin Jack Rose Katie Rebecca Kelly Jimmy Julia Lilly Mike Louis Tommy Jake Jessica Jerry Lily Zoe Eric Alan Lisa Joseph Emily Oscar Andy Molly Fiona Carol Helen Gary Susan Thomas Nathan James Ryan Adam Joseph Daniel Richard Charles Bill Julie Nancy Maria Amy""".split()
    a = list(dict.fromkeys(filter(one, a)))
    np.random.default_rng(322).shuffle(a)
    return a
