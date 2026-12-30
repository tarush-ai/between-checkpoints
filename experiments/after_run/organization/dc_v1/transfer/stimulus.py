"""Private bank compiler. All tokenization is delegated to a pinned CUDA service.

Descriptors use exclusive UTF-8 byte ends. Token coordinates are zero based.
Paths include every continuation token. Logit q predicts token q+1.
"""
from collections import defaultdict
from .core import digest, gpu, named, need, pin, require, Unsupported

SPLITS = ("construction", "calibration", "discovery", "matching", "challenge", "validation")
KEYS = ("evidence", "competitor", "previous", "first")


def check_model(model):
    require(all(pin(model[k]) for k in ("model_sha", "tokenizer_sha", "vocab_sha")),
            "model, tokenizer and valid vocabulary fingerprints")
    require(all(type(model[k]) is int and model[k] > 0 for k in
                ("vocab_size", "context", "layers", "width", "units", "heads")),
            "model dimensions")
    require(named(model["mlp"]) and named(model["positions"]), "architecture")


def _encoding(witness, text, model, device):
    require(witness["device"] == device and witness["tokenizer_sha"] == model["tokenizer_sha"]
            and witness["vocab_sha"] == model["vocab_sha"]
            and witness["bytes_sha"] == digest(text), "tokenizer binding")
    need(witness["roundtrip"] is True and witness["valid_ids"] is True, "unverified_bytes_or_id")
    ids, ends = witness["ids"], witness["ends"]
    need(ids and len(ends) == len(ids) and ends[-1] == len(text.encode("utf-8"))
         and all(type(b) is int and a < b for a, b in zip([0] + ends, ends)),
         "invalid_byte_boundaries")
    need(all(type(i) is int and 0 <= i < model["vocab_size"] for i in ids), "vocabulary")
    return ids, ends


def answer_paths(ids, branches, mode, limit):
    require(mode in ("single", "complete"), "unknown scoring convention")
    paths = []
    for branch in branches:
        need(branch[:len(ids)] == ids, "retokenized_prefix")
        path = branch[len(ids):]
        need(path, "empty_answer")
        if mode == "single":
            need(len(path) == 1, "multi_token_single_site")
        need(len(branch) - 1 <= limit, "continuation_overflow")
        paths.append(path)
    need(len(paths) == 2 and paths[0] != paths[1], "collapsed_choices")
    # A prefix event includes the other candidate. Require a terminator in that case.
    n = min(map(len, paths))
    need(paths[0][:n] != paths[1][:n], "nested_choices")
    return paths


def _row(spec, encoded, model, device, padded):
    if spec["operation"] == "K03":
        from .banks import check_grammar
        check_grammar(spec)
    text, answers = spec["text"], spec["answers"]
    if spec["operation"] == "K10":
        need(pin(spec.get("audit_sha")), "missing_label_audit")
    ids, ends = _encoding(encoded[text], text, model, device)
    need(len(ids) <= padded <= model["context"], "prompt_overflow")
    anchor = spec["anchors"]
    need("feature" in anchor and all(v in ends for v in anchor.values()), "split_feature")
    sites = {name: ends.index(end) for name, end in anchor.items()}
    q = len(ids) - 1
    keys = [sites.get("evidence"), sites.get("competitor"), q - 1 if q else None, 0]
    branches = [_encoding(encoded[text + ans], text + ans, model, device)[0] for ans in answers]
    paths = answer_paths(ids, branches, spec["mode"], min(padded, model["context"]))
    if spec["operation"] == "K06" and spec["nuisance"]["a"]:
        need(ids[sites["evidence"]] == spec["nuisance"]["boundary_id"],
             "boundary_special_token_mismatch")
    need(spec.get("audit_required") is None or pin(spec.get("audit_sha")), "missing_label_audit")
    need(spec.get("boundary_supported", True), "unverified_boundary_convention")
    if not spec.get("expected_mention", False):
        for path in paths:
            need(all(ids[i:i+len(path)] != path for i in range(len(ids)-len(path)+1)),
                 "unintended_answer_mention")
    meta = dict(spec["nuisance"])
    if "noun_start" in sites:
        start, end = sites["noun_start"], sites["feature"]
        need(start < end, "empty_noun")
        meta.update(noun_token_length=end-start, final_token=ids[end])
    # Raw text is never exported. Retain the answer strings and full causal token path privately.
    return dict(token_ids=ids, valid_length=len(ids), padding=padded-len(ids),
                valid_positions=[0, len(ids)], feature_q=sites["feature"], sites=sites,
                score_q=q, answer_position=q+1, paths=paths, nuisance=meta,
                teacher_forcing=[dict(input_ids=ids+p[:-1], logit_q=list(range(q, q+len(p))))
                                 for p in paths],
                key_positions=dict(zip(KEYS, keys)),
                key_valid=[k is not None for k in keys],
                key_alias=[keys.index(k) if k is not None and k in keys[:i] else -1
                           for i, k in enumerate(keys)],
                site_id=digest([model["model_sha"], model["tokenizer_sha"], model["positions"],
                                padded, ids, q, spec.get("attention_policy", "causal")]),
                prefix_id=digest([model["tokenizer_sha"], ids]),
                text_id=digest(text), support="eligible", reason=None)


def _deny(row, why):
    row.update(support="unsupported", reason=why)


def _duplicates(rows, embargo):
    buckets = defaultdict(list)
    for r in rows:
        if "prefix_id" in r:
            buckets[r["prefix_id"]].append(r)
            if r["prefix_id"] in embargo or r["text_id"] in embargo:
                _deny(r, "prior_split_collision")
    for group in buckets.values():
        if len(group) < 2:
            continue
        # Distinct endpoints may share a physical reading. Neither becomes a replicate.
        alias = group[0].get("alias")
        valid = (named(alias) and all(r.get("alias") == alias for r in group)
                 and len({r["site_id"] for r in group}) == 1
                 and len({r["cluster"] for r in group}) == 1
                 and len({r["label_id"] for r in group}) == len(group))
        for r in group:
            if not valid:
                _deny(r, "undeclared_duplicate")
            else:
                r["alias_of"] = group[0]["row_id"]


def compile_bank(specs, *, model, bank, split, padded, device, encode, embargo, source_sha):
    """encode(texts, model, device) returns byte-bound CUDA witnesses keyed by text.

    embargo contains only digests of *earlier* permitted inputs on
    the current side of the boundary. Validation checks past inputs, never vice versa.
    """
    gpu(device)
    check_model(model)
    require(specs and split in SPLITS and named(bank) and pin(source_sha), "bank provenance")
    require(len({s["row_id"] for s in specs}) == len(specs), "row identity")
    texts = {}
    for s in specs:
        require(s["split"] == split and all(named(s[k]) for k in
                ("row_id", "template", "source", "family", "operation", "condition",
                 "label_id", "exchangeability", "cluster", "text")), "anonymous or mixed split")
        require(type(s["gold"]) is int and s["gold"] in (0, 1) and len(s["answers"]) == 2
                and all(isinstance(a, str) and a.strip() for a in s["answers"])
                and isinstance(s["interference"], list) and isinstance(s["nuisance"], dict),
                "binary labels or design")
        require(not any(digest([k, s[k]]) in embargo for k in
                        ("source", "cluster", "family", "template", "label_id")), "split provenance reused")
        for string in [s["text"]] + [s["text"]+a for a in s["answers"]]:
            texts[string] = None
    encoded = encode(list(texts), model, device)
    rows = []
    for s in specs:
        r = {k: v for k, v in s.items() if k not in ("text","reviewed_forms")}
        r.update(text_id=digest(s["text"]), assigned_index=len(rows))
        try:
            r.update(_row(s, encoded, model, device, padded))
        except Unsupported as exc:
            _deny(r, str(exc))
            # Retain scorable path metadata even when single-token pricing failed.
            if str(exc) == "multi_token_single_site":
                branches = [encoded[s["text"]+a]["ids"] for a in s["answers"]]
                prefix = encoded[s["text"]]["ids"]
                r["token_ids"] = prefix
                r["paths"] = [z[len(prefix):] if z[:len(prefix)] == prefix else None for z in branches]
        rows.append(r)
    _duplicates(rows, embargo)
    coverage = [dict(row_id=r["row_id"], family=r["family"], template=r["template"],
                     operation=r["operation"], eligible=r["support"] == "eligible",
                     reason=r["reason"], paths=r.get("paths")) for r in rows]
    result = dict(v=1, model=model, bank=bank, split=split, source_sha=source_sha,
                  padded=padded, rows=rows, coverage=coverage,
                  eligible_mask=[c["eligible"] for c in coverage],
                  unsupported=[c for c in coverage if not c["eligible"]])
    return {**result, "bank_id": digest(result)}


def intact(bank):
    require(bank["bank_id"] == digest({k: v for k, v in bank.items() if k != "bank_id"}),
            "bank changed after compilation")


def effect_view(bank, task, operation, device):
    """One-token CUDA view for 02. A longer continuation cannot be reduced to its first ID."""
    intact(bank)
    t = gpu(device)
    require(bank["split"] == task["split"] and task["bank"] == bank["bank_id"], "score task")
    rows = [r for r in bank["rows"] if r["operation"] == operation and r["support"] == "eligible"]
    need(rows, "empty_eligible_set")
    need(all(len(r["paths"]) == 2 and all(len(p) == 1 for p in r["paths"]) and "gold" in r
             for r in rows), "requires_separate_full_path_or_authentic_successor_arm")
    def indices(x):
        return t.tensor(x, dtype=t.long, device=device)
    p = bank["padded"]
    ids = indices([r["token_ids"]+[0]*(p-len(r["token_ids"])) for r in rows])
    valid = t.arange(p, device=device)[None,:] < indices([len(r["token_ids"]) for r in rows])[:,None]
    order = indices([[r["gold"],1-r["gold"]] for r in rows])
    sites = set.intersection(*(set(r.get("sites",{})) for r in rows))
    return dict(task=task, ids=ids, valid=valid, score=indices([r["score_q"] for r in rows]),
                answers=indices([[x[0] for x in r["paths"]] for r in rows]), order=order,
                sites={k:indices([r["sites"][k] for r in rows]) for k in sorted(sites)},
                row_ids=[r.get("row_id",r.get("row")) for r in rows])
