"""Freeze distinct C4 documents and sites without inspecting outcomes."""

import gzip, hashlib, json, random, csv
from urllib.parse import urlsplit
import numpy as np
from tokenizers import Tokenizer
from releases import cache, HERE, write


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare():
    rows = list(csv.DictReader((HERE / "checkpoints.csv").open()))
    main = rows[0]
    for r in rows:
        if r["ref"] == "main" or r["step"] == "29042" and r["seed"] == "default":
            d = cache / r["revision"]
            assert digest(d / "model.safetensors") == r["weight_sha256"]
            for name, key in [
                ("config.json", "config"),
                ("tokenizer.json", "tokenizer"),
            ]:
                b = (d / name).read_bytes()
                assert (
                    hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == r[key]
                )
    tok = Tokenizer.from_file(str(cache / main["revision"] / "tokenizer.json"))
    rng = random.Random(1713)
    with gzip.open(cache / "c4.gz") as f:
        lines = f.readlines()
    order = list(range(len(lines)))
    rng.shuffle(order)
    docs = []
    seen = set()
    ids = []
    manifest = []
    for n, i in enumerate(order):
        x = json.loads(lines[i])
        host = urlsplit(x["url"]).hostname
        if not host or host in seen:
            continue
        t = tok.encode(x["text"], add_special_tokens=False).ids
        if len(t) < 512:
            continue
        h = hashlib.sha256(np.asarray(t[:512], dtype="<i4").tobytes()).hexdigest()
        if h in seen:
            continue
        seen.update([host, h])
        ids.append(t[:512])
        split = (
            "calibration"
            if len(ids) <= 32
            else "discovery"
            if len(ids) <= 288
            else "evaluation"
        )
        manifest.append(
            dict(
                split=split,
                line=i,
                sha256=h,
                site_sha256=hashlib.sha256(host.encode()).hexdigest(),
            )
        )
        if len(ids) == 800:
            break
    assert len(ids) == 800
    a = np.array(ids, dtype="<i4")
    np.save(cache / "panel.npy", a)
    write("splits.csv", manifest)
    v = [
        tok.decode([i], skip_special_tokens=False) for i in range(tok.get_vocab_size())
    ]
    (cache / "vocab.json").write_text(json.dumps(v))
    info = dict(
        revision=json.loads((cache / "c4.json").read_text())["sha"],
        shard="en/c4-validation.00000-of-00008.json.gz",
        sha256=digest(cache / "c4.gz"),
        examined=n + 1,
        eligible=len(ids),
        seed=1713,
        panel=digest(cache / "panel.npy"),
        vocab=digest(cache / "vocab.json"),
        fixture=tok.encode("red car.", add_special_tokens=False).ids,
    )
    (HERE / "inputs.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    prepare()
