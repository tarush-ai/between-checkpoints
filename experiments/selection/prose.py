"""Fresh inputs for M020. Public enwiki, fixed release and offsets, no labels."""

from manifest import digest, put, sha


def acquire(cache, out):

    pages = []
    for offset in range(0, 800, 100):
        name = f"wiki-{offset}.json"
        p = cache / name
        url = (
            "https://datasets-server.huggingface.co/rows?dataset=wikimedia%2Fwikipedia&config=20231101.en&split=train&offset="
            + str(offset)
            + "&length=100"
        )
        if not p.exists():
            raise FileNotFoundError(f"Supply {p} from {url}")
        pages.append([url, name, sha(p), p.stat().st_size])
        print(name, p.stat().st_size)
    put(out / "sources.json", pages)


def make(cache, origin, codec, verify):
    import torch as t
    from runtime import D, idx
    from manifest import read

    pages = read(origin / "sources.json")
    entries = []
    for _, name, h, n in pages[4:] if verify else pages[:4]:
        p = cache / name
        assert sha(p) == h
        entries.extend(a["row"] for a in read(p)["rows"])
    # Whole raw source records transported without CPU text processing.
    raw = [a["text"].encode() for a in entries]
    z = t.frombuffer(bytearray(b"".join(raw)), dtype=t.uint8).to(D)
    size = t.tensor([len(b) for b in raw], device=D)
    pos = idx(420)[None, :]
    x = z[(size.cumsum(0)[:, None] - size[:, None] + pos).clamp_max(len(z) - 1)].long()
    allowed = (x >= 32) & (x < 127) & (x != 39)
    # Use a contiguous unmodified ASCII fragment ending at a word boundary.
    bad = (~allowed) | ((x == 32) & (x.roll(1, 1) == 32)) | (pos >= size[:, None])
    start = t.where(bad, pos, -1).cummax(1).values + 1
    good = (x == 32) & (pos - start >= 200)
    end = good.long().argmax(1)
    first = start.gather(1, end[:, None])
    off = first + idx(200)[None, :]
    y = x.gather(1, off.clamp_max(419))
    y = y.masked_fill(
        idx(200)[None, :] >= t.where(y == 32, idx(200), 0).amax(1)[:, None], -1
    )
    permit = good.any(1) & (y[:, 0] > 32) & ((y >= 0).sum(1) >= 160)
    rows = idx(len(entries))[permit]
    tokens, _ = codec.encode(y[rows])
    rows = rows[(tokens >= 0).sum(1) >= 32]
    n = 128 if verify else 64
    print("documents supported", len(rows), "required", n)
    assert len(rows) >= n
    rows = rows[:n]
    assert len(set(entries[i]["id"] for i in rows.tolist())) == n
    codec.documents = [bytes(v[v >= 0].tolist()).decode() for v in y[rows]]
    return [
        dict(
            id=entries[i]["id"],
            url=entries[i]["url"],
            start=int(first[i]),
            sha=digest(doc),
        )
        for i, doc in zip(rows.tolist(), codec.documents)
    ]
