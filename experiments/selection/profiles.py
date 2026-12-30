"""Device reference vectors for hand-segmented ASCII pieces and reviewed metadata."""

from manifest import digest, read, sha, roster
from runtime import ten, idx
import torch as t


def reference(root, profile):
    if (root / "tokenizer.json").exists():
        model = read(root / "tokenizer.json")["model"]
        vocab, merges = model["vocab"], model["merges"]
    else:
        vocab = read(root / "vocab.json")
        merges = (root / "merges.txt").read_text().splitlines()[1:]
    pairs = [z.split(" ") if isinstance(z, str) else z for z in merges if z]
    # No use of fast rank table, segmentation, token inverse or grouped scatter.
    rules = ten([[vocab[a], vocab[b], vocab[a + b]] for a, b in pairs])
    tests = [
        ["red", " car", "."],
        [" 7"],
        [" 42"],
        ["He", " said", ' "', "yes", '".'],
        [" leads"],
        [" is"],
        [" are"],
        ["The", " dog", " behind", " the", " cats"],
        ["1", " +", " 2", " ="],
    ]
    if profile == "split-digits":
        tests[1:3] = [[" ", "7"], [" ", "4", "2"]]
        tests[-1] = ["1", " +", " ", "2", " ="]
    units = [w for row in tests for w in row]
    x = ten(
        [
            [vocab["Ġ" if c == " " else c] for c in w] + [-1] * (10 - len(w))
            for w in units
        ]
    )
    for _ in range(10):
        ok = (x[:, :-1, None] == rules[:, 0]) & (x[:, 1:, None] == rules[:, 1])
        ranks = t.where(ok, idx(len(rules)), len(rules)).amin(2)
        r, j = ranks.min(1)
        if int(r.min()) == len(rules):
            break
        i = idx(len(x))[r < len(rules)]
        x[i, j[i]] = rules[r[i], 2]
        src = (
            idx(10)[None, :]
            + ((idx(10)[None, :] > j[:, None]) & (r < len(rules))[:, None]).long()
        )
        x = t.nn.functional.pad(x, (0, 1), value=-1).gather(1, src)
    gold = {}
    offset = 0
    for row in tests:
        y = x[offset : offset + len(row)]
        gold["".join(row)] = y[y >= 0].tolist()
        offset += len(row)
    return gold


def qualify(cache, origin):
    from tokenizer_gpu import BPE

    models = {}
    for name, r in roster(True).items():
        root = cache / name
        meta = read(origin / (name + ".json"))
        assert r == meta["row"]
        files = meta["files"]
        assert all(sha(root / n) == h for n, h in files.items())
        profile = "split-digits" if name == "bhanu98" else "gpt2"
        policy = dict(
            ascii_profile=profile,
            ascii_review=True,
            special_review=True,
            bos="none",
            ascii_normalization_identity=True,
            tokenizer=digest(
                {
                    n: h
                    for n, h in files.items()
                    if n in ("tokenizer.json", "merges.txt", "vocab.json")
                }
            ),
            native_vectors=reference(root, profile),
        )
        print(name, policy["native_vectors"])
        BPE(root, policy)
        models[name] = dict(files=files, row=r, policy=policy)
    return dict(models=models)
