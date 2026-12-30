"""P5 v3 projection contract for one authenticated, authorized packet on device."""
from .lineage import require, pin, Missing

PRE = {"F", "E", "A2", "arg", "CE", "train_summary"}
MOTION = {"theta", "grad", "movement", "alignment", "moment1", "moment2", "T512"}
POST = {"N", "stats", "D", "scores", "C", "edges", "key", "evidence", "H", "Bedge",
        "natural", "natural_edit", "copy_edit", "copy_summary", "context_summary",
        "copy_margin", "context_margin"}
ARMS = ("B1U1430.terminal", "B1U396.terminal", "B1U1430.all",
        "B1U809.terminal", "B7U439.terminal")
SITES = {"N": 31, "lexical_score": 30, "lexical_product": 31, "binding": 31, "key": 30,
         "evidence": [21, 25], "copy": 36, "copy_key": 13, "context": 35}


def sites(table, bank):
    require(table["bank"] == bank and table["positions"] == SITES and
            tuple(table["arms"]) == ARMS and table["present"] == [True]*5 and
            table["padding_checked"] is True and table["order_checked"] is True and
            table["invalid"] == list(range(160, 192)), "site contract")
    ids = table["prompt_ids"]
    require(len(set(ids)) == len(ids) == 248 and all(ids), "prompt identities")
    prefix = table["lexical_prefix_hashes"]
    require(len(prefix) == 64 and len(set(prefix)) == 32 and prefix[::2] == prefix[1::2],
            "prefix mismatch")
    for p in prefix:
        pin(p)
    require(len(table["options"]) == 152 and all(len(pair) == 2 and pair[0] != pair[1]
            and all(type(i) is int and 0 <= i < 50280 for i in pair) for pair in table["options"]),
            "options")
    return table


def lexical(h, scores, labels):
    """Pair equal prefixes only for H. Option equality and reversal require separate checks."""
    import torch as t
    require(h.is_cuda and h.device == scores.device and h.ndim == 2 and
            scores.shape == (64,4) and h.shape[0] == len(labels) == 64 and
            t.equal(h[::2].contiguous().view(t.uint8),h[1::2].contiguous().view(t.uint8)),
            "lexical parity")
    keep = []
    for i in range(0, 64, 2):
        x, y = scores[i], scores[i+1]
        require(t.equal(x[2], y[2]), "partition parity")
        keep.append(i)
        if labels[i] == labels[i+1]:
            require(t.equal(x, y), "duplicate score")
        elif labels[i] == labels[i+1][::-1]:
            require(t.equal(x[:2], y[:2].flip(0)) and t.equal(x[3], -y[3]), "reversed label")
        else:
            keep.append(i+1)
    return dict(unique_H=h[::2].clone(), contrast_rows=keep, scores=scores[keep].clone(),
                aliases=[i//2 for i in range(64)], independent_prefixes=32)


def raw_fields(wanted):
    wanted = set(wanted)
    if not wanted <= PRE | POST | MOTION:
        raise Missing("unavailable P5 operand")
    if wanted & (PRE | MOTION):
        wanted.update(("M", "slots", "T512"))
    if wanted & {"scores", "H"}:
        wanted.update(("scores", "H"))
    if "natural_edit" in wanted:
        wanted.add("natural")
    return sorted(wanted)


def legacy_parts(buf, k, ids):
    """Privileged projector only. Keep native half, summary type and address distinct."""
    require(buf.is_cuda and buf.numel() == (442424 if k else 294968), "legacy extent")
    out, cursor = {}, 0
    for name, n in (("train", 0), ("copy", 32), ("context", 24)):
        if name == "train" and not k:
            continue
        out[name+"_summary"] = buf[cursor:cursor+147456].reshape(2, 3, 24576)[:, :, ids].clone()
        cursor += 147456
        if n:
            out[name+"_margin"] = buf[cursor:cursor+n].clone()
            cursor += n
    return out


def validate_train(x, k):
    import torch as t
    m, slot, b = x["M"], x["slots"][:, 0], x["T512"]
    require(k > 0 and (m <= 1).all() and not m[:, -1].any(), "shifted support")
    rows = t.arange(96, device=m.device)
    count = m.long().sum(1)
    valid = count > 0
    word, pair = slot[:, 2], slot[:, 3]
    pos = (word & 4095)-1
    expected = ((pos+1) | (valid.long()<<12) | ((rows//48)<<13) | (count<<14)
                | (valid.long()<<26) | (1<<30))
    require(t.equal(slot[:, 0], rows+96*(k-1)) and t.equal(slot[:, 1], slot[:, 0]*2048)
            and t.equal(word, expected) and ((pos[~valid] == -1) & (pair[~valid] == -1)).all()
            and ((pos[valid] >= 0) & (pos[valid] < 2047)).all()
            and m[rows[valid], pos[valid]].all() and ((pair[valid] >> 32) >= 0).all()
            and ((pair[valid] >> 32) < 50280).all() and ((pair[valid] & 0xffffffff) < 50280).all(),
            "sample order")
    c, diag = b[256:384].view(t.int32), b[:256].view(t.float64)
    require(t.equal(c[:2].long(), count.view(2, 48).sum(1)) and
            t.equal(c[2:7], c.new_tensor([196608, 2047, 4, 99, 1])) and not c[8:].any()
            and (b[384:483] == 31).all() and not b[483:].any() and diag.isfinite().all()
            and (c[7] | (1<<11) | (1<<12) | (1<<15)) == 2147483647
            and (diag[((c[7] >> rows[:32]) & 1) == 0] == 0).all(), "telemetry")
    if "F" in x:
        f = x["F"]
        require(f[valid].isfinite().all() and (f.view(t.int32)[~valid] == 0x7fc00000).all(), "F")
    if "E" in x:
        require((x["E"][~valid] == 0).all(), "E invalid rows")
    if "CE" in x:
        require((x["CE"].view(t.int32)[~m[:, :-1].bool()] == 0).all(), "CE mask")
    if "arg" in x:
        a = x["arg"].long()
        require(((a >= 0) & (a < 262144) & ((a & 131071) < 98304)).all(), "extrema")
    return dict(row_valid=valid, position=pos, half=rows//48, support=count, denominator=196608,
                F_probability=valid.double()/count.clamp_min(1), coefficient=diag[6].clone(),
                step_norm=diag[14].clone(), max_step=diag[30].clone())


def project(packet, record, table, addresses, wanted, device):
    """Assumes verified parts and addresses in request order. No O rows leave here."""
    import torch as t
    k, n = record.k, len(addresses)
    require(packet["sha"] == record.observation and packet["addresses"] == addresses and
            packet["bank"] == table["bank"] and packet["post"] == k and
            packet["pre"] == (k-1 if k else None) and packet["mode"] == "P5-v3"
            and packet["binding_checked"] is True and packet["slots_checked"] is True, "header")
    x = packet["fields"]
    require(set(x) == set(raw_fields(wanted)) and
            (k or not set(x) & (PRE | MOTION)), "phase")
    dims = dict(F=(96,n), E=(96,n), A2=(2,n), arg=(2,n), M=(96,2048), slots=(96,1,4),
                CE=(96,2047), N=(64,n), D=(128,n), stats=(3,n), scores=(128,4), C=(32,n),
                edges=(32,16,12), key=(32,n), evidence=(8,2,n), H=(312,384), Bedge=(32,16,12,2),
                natural=(64,), natural_edit=(5,64,2), copy_edit=(5,32), T512=(512,),
                copy_margin=(32,), context_margin=(24,))
    dtypes = dict(slots=t.int64, M=t.uint8, T512=t.uint8, arg=t.int32)
    out = {}
    for name, value in x.items():
        shape = dims.get(name, (2,3,n) if name.endswith("_summary") else (3,n))
        require(value.device == device and value.is_cuda and tuple(value.shape) == shape and
                value.dtype == dtypes.get(name, t.float32) and value.is_contiguous(), "field")
        if name == "alignment":
            require((value.isfinite() | (value.view(t.int32) == 0x7fc00000)).all(), "alignment")
        elif name != "F":
            require(value.isfinite().all(), "nonfinite")
        if name in {"A2", "theta", "grad", "movement", "moment1", "moment2"}:
            require((value >= 0).all(), "negative energy/norm")
        if name in {"edges", "Bedge"}:
            require(((value >= 0) & (value <= 1)).all(), "edge")
        if name in wanted:
            out[name] = (value[:96] if name in ("D", "scores") else value).clone()
    if "D" in out:
        out["D"] = {"lexical_q31":out["D"][:64].clone(),"binding_q31":out["D"][64:].clone()}
    if "slots" in x:
        out["support"] = validate_train(x, k)
        if "CE" in wanted:
            out["support"]["shifted_mask"] = x["M"][:,:-1].bool().clone()
    if "arg" in out:
        arg = out["arg"]
        out["extrema"] = dict(row=(arg & 131071)//2048 + arg.new_tensor([[0], [48]]),
                              position=(arg & 131071) % 2048, negative=(arg >> 17).bool())
    if "H" in x:
        parity = lexical(x["H"][64:128], x["scores"][:64], table["options"][:64])
        if "scores" in wanted:
            out["lexical"] = {k:v for k,v in parity.items() if k != "unique_H"}
        if "H" in wanted:
            h = out.pop("H")
            out["H"] = {name: h[i:j].clone() for name, i, j in (
                ("N",0,64), ("lexical_q30",64,128), ("binding_q31",128,160),
                ("copy_q36",192,224), ("context_q35",224,248), ("lexical_q31",248,312))}
    return out


def legacy_table(bank):
    """Project transfer.legacy.bind output without serializing token sequences."""
    from .lineage import digest
    sha = pin(bank["bank_id"])
    require(sha == digest({k:v for k,v in bank.items() if k != "bank_id"})
            and bank["bank"] == "legacy-v3" and bank["padded"] == 37, "legacy freeze")
    rows = bank["rows"]
    require(len(rows) == 248 and [r["row"] for r in rows] == list(range(248)), "panel order")
    for i,r in enumerate(rows):
        q = 30 if 64 <= i < 128 else 31 if i < 160 else None if i < 192 else 36 if i < 224 else 35
        require(r["score_q"] == q and r["placeholder"] == (160 <= i < 192)
                and r["H"] == (None if q is None else i), "score site")
        if 64 <= i < 128:
            require(r["product_q"] == [31] and r["exposed_H"] == i+184, "lexical site")
        if 128 <= i < 160:
            require(r["keys"] == [21,25] and 30 in r["product_q"] and
                    r["evidence_ref"] == [[i-i%4,21],[i-i%4,25]], "binding site")
        if 192 <= i < 224:
            require(r["keys"] == [13] and r["product_q"] == [36], "copy site")
    arms = bank["arms"][5:]
    require(all(a["literal_available"] for a in bank["arms"]) and
            [tuple(a["literal"][0][1:]) for a in arms] == [(1,1430,"q31"),(1,396,"q31"),
             (1,1430,"all"),(1,809,"q31"),(7,439,"q31")], "P5 arms")
    return sites(dict(bank=sha,positions=SITES,arms=ARMS,present=[True]*5,
                      padding_checked=True,order_checked=True,invalid=bank["unsupported"],
                      prompt_ids=[digest([sha,i]) for i in range(248)],
                      lexical_prefix_hashes=[digest([r["token_ids"][:31],r["padded"],30])
                                             for r in rows[64:128]],
                      options=[r["options"] for r in rows[64:160]+rows[192:]]),sha)


def legacy_input(raw, attest, h, scores, evidence, weights):
    """Prepare input views independently of the subsequent analysis."""
    import torch as t
    from .lineage import digest
    require(digest(raw) == pin(attest["raw"]) and attest["verified"] is True and
            attest["origin"] and attest["scope"] == "legacy-v3", "legacy provenance")
    rows = raw["rows"]
    require(len(rows) == 248 and len(weights) == 64 and h.shape == (312,384) and
            scores.shape == (128,4) and evidence.shape[:2] == (32,2)
            and evidence.is_cuda and weights.is_cuda and h.is_cuda and scores.is_cuda,
            "legacy operands")
    require(all(row["row"] == i and len(row["token_ids"]) ==
                (32 if i < 192 else 37 if i < 224 else 36) for i,row in enumerate(rows)),
            "physical prompts")
    require(len({row["prompt_id"] for row in rows}) == 248 and
            sum(len(row["token_ids"]) for row in rows) == 8192, "prompt roster")
    require(weights.shape == (64,) and weights.isfinite().all() and (weights > 0).all()
            and t.equal(weights,weights.new_tensor([r["weight"] for r in rows[:64]])),
            "natural weights")
    prefix = [r["token_ids"][:31] for r in rows[64:128]]
    require(prefix[::2] == prefix[1::2] and len(set(map(tuple,prefix))) == 32,
            "lexical prefixes")
    lexical(h[64:128],scores[:64],[r["options"] for r in rows[64:128]])
    # This independent 32-host reference must be supplied before collapsing to 8 quartets.
    require(evidence.isfinite().all() and t.equal(evidence.contiguous().view(t.uint8),
            evidence[::4].repeat_interleave(4,dim=0).contiguous().view(t.uint8)),
            "quartet parity")
    require(all(len(r["options"]) == 2 for r in rows[160:192]),"placeholder roster")
    require(raw["freeze"]["common60"] == pin(attest["common_sha"]) and
            raw["tokenizer_sha"] == pin(attest["tokenizer_sha"]), "legacy identity")
    packet = {k:raw[k] for k in ("rows","tokenizer_sha","freeze","roles","witnesses","allowed")}
    packet.update(operator="right-padded-248x37-f32",score="binding-v2",alias_bits_equal=True,
                  weights_verified=True,valid_positions=8192,common_sha=attest["common_sha"])
    return dict(packet=packet,placeholder_options=[r["options"] for r in rows[160:192]],
                origin=attest["origin"])
