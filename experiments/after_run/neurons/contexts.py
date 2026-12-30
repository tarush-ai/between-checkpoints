"""Opportunities, never word labels inferred from the sampled product itself."""


def vocabulary():
    # Transport the serialized vocabulary. Classification of tokens is on device.
    buf = zlib.decompress(base64.b64decode(req["tokenizer"]))
    assert sha(buf) == "30d71356c5ba154006df5bbb4a0583fc434525ceeb2f27a7d8a237ce5db26dc6"
    names = json.loads(buf)["model"]["vocab"]
    by_id = [""] * 65536
    for word, num in names.items():
        by_id[num] = word
    rawbytes = bytearray(b"".join(w.encode("utf-8")[:24].ljust(24, b"\0") for w in by_id))
    data = t.frombuffer(rawbytes, dtype=t.uint8).cuda().view(-1, 24).long()

    def symbol(ch):
        c = T(list(ch.encode()), I)
        return (data.unfold(1, len(c), 1) == c).all(-1).sum(-1)

    spaces = symbol("Ġ")
    nl = symbol("Ċ")
    tabs = symbol("ĉ")
    start = 2 * ((data[:, 0] == 196) & (data[:, 1] == 160)).long()
    q = data[ar(len(data))[:, None], (start[:, None] + ar(16)).clamp_max(23)]
    upper = (q >= 65) & (q <= 90)
    lower = (q >= 97) & (q <= 122)
    length = (data != 0).sum(1) - start
    letters = ((lower | upper).sum(1) == length) & (length > 0)
    masked = q.masked_fill(~(lower | upper), 0)
    table = dict(
        spaces=spaces,
        nl=nl,
        tabs=tabs,
        quote=symbol('"'),
        opening=symbol("("),
        closing=symbol(")"),
        depth=sum(symbol(c) for c in "([{") - sum(symbol(c) for c in ")]}"),
        stop=symbol(".") + symbol("!") + symbol("?"),
        title=letters & upper[:, 0] & (length > 1),
        caps=letters & (length >= 2) & (length <= 5) & (upper.sum(1) == length),
        length=length,
        letters=letters,
        initial=masked[:, 0],
        chars=masked,
        punct=symbol(",") + symbol(";") + symbol(":"),
        heading=symbol("#") + symbol("-") + symbol("*"),
    )
    return table


def native_row(k, get, buf):
    def field(n, dtype):
        spec = wire["update"][n]
        return t.frombuffer(
            buf, offset=spec["offset"], dtype=dtype, count=math.prod(spec["shape"])
        ).cuda()

    mask0 = get("M")
    cnt = mask0.sum(1)
    active = cnt > 0
    rows = ar(96)
    rid, base, word, pair = field("slots", I).view(96, 4).T
    pos = (word & 4095) - 1
    i = pos.clamp(0, 2046)
    source = ledger[k - 1]
    assert t.equal(source[:, 0], rid) and t.equal(source[:, 6], pos) and t.equal(source[:, 7], cnt)
    assert (rid == 96 * (k - 1) + rows).all() and (base == 2048 * rid).all()
    assert (
        (pos + 1)
        | (active.long() << 12)
        | ((rows // 48) << 13)
        | (cnt << 14)
        | (active.long() << 26)
        | (1 << 30)
        == word
    ).all()
    assert (mask0[:, :-1] == active[:, None]).all() and not mask0[:, -1].any()
    seq = (
        t.frombuffer(bytearray(os.pread(inputs["tokens"][0], 393216, 393216 * (k - 1))), dtype=t.int16)
        .cuda()
        .long()
        .view(96, 2048)
        & 65535
    )
    assert ((seq[rows, i] | (seq[rows, i + 1] << 32)).masked_fill(~active, -1) == pair).all()
    assert t.equal(source[:, 8], pair)
    ce = get("CE")
    f = get("F").view(96, U)[:, ids]
    e = get("E").view(96, U)[:, ids].abs()
    assert (ce[~active] == 0).all() and (e[~active] == 0).all() and f[active].isfinite().all()
    assert e.isfinite().all() and ce.isfinite().all()
    arg = field("arg", t.int32).view(2, U)[:, ids].long()
    assert ((arg & 131071) < 98304).all() and ((arg >> 17) <= 1).all()
    opt = field("T512", t.uint8)[:256].view(F)
    assert opt[24] == 0.9 and opt[6] > 0 and opt[6] <= 1
    return seq, source, active, i, ce, f.nan_to_num(), e, arg, opt[[6, 18, 22]]


def language(seq, pos, ce, active):
    rows = ar(96)
    j = ar(2048)
    prior = j <= pos[:, None]
    eos = seq == 50279

    def last(test, when=prior):
        return j.masked_fill(~(test & when), -1).amax(1)

    boundary = last(eos)
    current = prior & (j > boundary[:, None])
    quote = lex["quote"][seq]
    q = (quote * current).sum(1)
    punct = lex["stop"][seq] > 0
    paren = ((lex["opening"][seq] - lex["closing"][seq]) * current).sum(1)
    depth = (lex["depth"][seq] * current).sum(1)
    line = last(lex["nl"][seq] > 0, current)
    leading = (line + 1).clamp(0, 2047)
    indent = lex["spaces"][seq[rows, leading]]
    tabs = lex["tabs"][seq[rows, leading]]
    nxt = seq[rows, pos + 1]
    cur = seq[rows, pos]
    after = seq[rows, (pos + 2).clamp_max(2047)]
    nl = lex["nl"][nxt] > 0
    # Strict subset of single-token two- and three-letter parenthetical initialisms.
    caps = lex["caps"][seq]
    opening = lex["opening"][seq] == 1
    close0 = lex["closing"][seq] == 1
    isdef = caps & opening.roll(1, 1) & close0.roll(-1, 1) & (j >= 4) & (j < 2047)
    initial = lex["initial"][seq]
    spelled = t.zeros_like(isdef)
    for size in (2, 3):
        use = lex["length"][seq] == size
        for n in range(size):
            use &= initial.roll(1 + size - n, 1) == lex["chars"][seq, n]
        spelled |= use
    mentions = isdef & spelled
    # Repeated alphabetic forms versus equal-length one-substitution mentions.
    # Compare against the next token only. This is not an error label.
    matchlen = (
        (lex["length"][seq] == lex["length"][nxt, None])
        & lex["letters"][seq]
        & (lex["length"][nxt, None] >= 5)
    )
    candidates = current & matchlen & lex["letters"][nxt, None] & (seq != nxt[:, None])
    edit = t.zeros_like(candidates)
    a, b = t.where(candidates)
    edit[a, b] = (lex["chars"][seq[a, b]] != lex["chars"][nxt[a]]).sum(-1) == 1
    # Keep sampled positions with complete local histories. All target features are separate.
    p = pos[:, None] + ar(17) - 15
    context = seq[rows[:, None], p.clamp(0, 2047)].masked_fill(p < 0, 65535)
    prior_doc = last(eos, j < boundary[:, None])
    # Approximate pre-boundary lexical overlap with a 64-bin presence sketch.
    # Keep only alphabetic nontrivial words. An empty set is missing, never a perfect match.
    content = lex["letters"][seq] & (lex["length"][seq] >= 4)

    def vocabulary_set(end, start):
        incl = content & (j > start[:, None]) & (j < end[:, None]) & (j >= end[:, None] - 64)
        bits = t.zeros((96, 64), device=dev, dtype=I)
        bits.scatter_add_(1, seq % 64, incl.long())
        return ((bits > 0).long() << ar(64)).sum(1)

    prior_words = vocabulary_set(boundary, prior_doc)
    internal = vocabulary_set(last(punct, current), boundary)
    words = t.stack([prior_words, internal], 1)
    topic = prior_doc
    delimiters = t.stack(
        [
            boundary,
            pos - last(quote > 0),
            q % 2,
            paren,
            depth,
            pos - line,
            indent,
            tabs,
            pos - last(punct),
            pos - last(lex["punct"][seq] > 0),
            nl,
            lex["heading"][after] > 0,
            lex["spaces"][after] < indent,
            ((seq == cur[:, None]) & current & (j < pos[:, None])).sum(1),
            ((seq == nxt[:, None]) & current).sum(1),
            edit.sum(1),
            (mentions & current & (seq == cur[:, None])).any(1),
            lex["caps"][cur],
            topic,
            last(edit, current),
            last((seq == nxt[:, None]), current),
            lex["title"][nxt],
            lex["nl"][cur] > 0,
            (isdef & current & (seq == cur[:, None])).any(1),
        ],
        1,
    )
    # An exception requires the same two-token key with two concordant successors,
    # followed by a different one and a fourth encounter in this document.
    key = seq[:, :-1] + 65536 * seq[:, 1:]
    order = key.argsort(dim=1, stable=True)
    token = seq.gather(1, (order + 2).clamp_max(2047))
    sorted_key = key.gather(1, order)
    same = sorted_key[:, :-3] == sorted_key[:, 3:]
    doc = eos.long().cumsum(1).gather(1, order)
    same &= (doc[:, :-3] == doc[:, 3:]) & (order[:, 3:] < 2046)
    violation = same & (token[:, :-3] == token[:, 1:-2]) & (token[:, 1:-2] != token[:, 2:-1])
    ix = violation.int().argmax(1)
    at = order[rows, ix + 3] + 1
    previous = order[rows, ix + 2] + 1
    exception = t.stack(
        [
            violation.sum(1),
            sorted_key[rows, ix],
            previous,
            at,
            token[rows, ix],
            token[rows, ix + 2],
            token[rows, ix + 3],
        ],
        1,
    )
    error = t.stack([ce[rows, previous.clamp_max(2046)], ce[rows, at.clamp_max(2046)]], 1)
    # Candidate motifs. No claim that these opportunities are sufficient.
    ordered = seq[:, :-1].sort(1).values
    name = lex["title"][ordered] & (ordered == ordered.roll(1, 1)) & (ar(2047) > 0)
    listing = (lex["nl"][seq[:, :-1]] > 0) & (lex["heading"][seq[:, 1:]] > 0)
    motif = t.stack(
        [
            name.sum(1),
            listing.sum(1),
            mentions.sum(1),
            violation.sum(1),
            same.sum(1),
            eos.sum(1),
            caps.sum(1),
            (quote > 0).sum(1),
        ],
        1,
    )
    return context.short(), delimiters.int(), exception, error, motif, words


def rare_extremes(seq, arg, ce, active):
    pos = (arg & 131071) + ar(2)[:, None] * 98304
    # Flattened position is unique to a half. Count the first absolute maximum once per unit.
    bins = t.bincount(pos.flatten(), minlength=196608)
    count, ix = bins.topk(12)
    row = ix // 2048
    j = ix % 2048
    hit = ix[:, None, None] == pos[None]
    by_layer = layered(hit).sum((1, 3))
    signed = (hit * (1 - 2 * (arg >> 17))).sum((1, 2))
    example = t.stack(
        [
            ix,
            count,
            signed,
            seq[row, j],
            active[row] & (j < 2047),
            j - ar(2048).masked_fill(~((seq[row] == 50279) & (ar(2048) <= j[:, None])), -1).amax(1),
        ],
        1,
    )
    loss = ce[row, j.clamp_max(2046)].masked_fill(~active[row] | (j == 2047), t.nan)
    return example.int(), by_layer.short(), loss
