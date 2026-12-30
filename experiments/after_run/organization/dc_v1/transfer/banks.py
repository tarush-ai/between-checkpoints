"""Versioned stimulus blueprints. These fixed templates are exposed construction material."""
from .core import digest, named, need, pin, require
from .stimulus import intact, KEYS

VERSION = "dc1-k-v1"
OPS = tuple(f"K{i:02d}" for i in range(1, 13))
NAMES = ("Mira", "Jo", "Nora", "Felix", "Tom", "Rae", "Lee", "Ada")
PLACES = ("Rome", "Paris", "London", "York", "Dover", "Lima", "Tokyo", "Oslo")
# Never inflect by concatenating a guessed suffix. Singular -s, irregular, unrelated
# rhymes, different lengths, and common stems are intentional strata.
NOUNS = (
    ("baker", "bakers", "regular"), ("pacemaker", "pacemakers", "regular"),
    ("mouse", "mice", "irregular"), ("child", "children", "irregular"),
    ("bus", "buses", "es"), ("class", "classes", "es"),
    ("goose", "geese", "irregular"), ("tooth", "teeth", "irregular"),
    ("glass", "glasses", "es"), ("fox", "foxes", "es"),
    ("maker", "makers", "regular"), ("speaker", "speakers", "regular"),
    ("man", "men", "irregular"), ("woman", "women", "irregular"),
    ("factory", "factories", "ies"), ("library", "libraries", "ies"),
)
FRAMES = ("near", "beside", "behind", "in front of")
# Written consonant / vowel x spoken consonant / vowel. Require independent audit.
ARTICLES = (("book", "hour", "unit", "apple"), ("cat", "honor", "user", "engine"),
            ("pen", "heir", "union", "island"), ("door", "honest man", "unicorn", "oak"))
TAGS = ("recency", "misleading_repeat", "attractor", "local_prior", "joint_port",
        "repetition", "last_opener", "alternative", "bypass", "spelling",
        "last_example", "digit_prior")
GRAMMAR_COHORTS = ("NX-original64", "NX-clean62", "NX-corrected64", "K03-v1")


def _ends(*parts):
    text, anchors = "", {}
    for part in parts:
        if isinstance(part, tuple):
            label, value = part
            text += value
            anchors[label] = len(text.encode())
        else:
            text += part
    if "feature" not in anchors:
        anchors["feature"] = anchors["evidence"]
    return text, anchors


def quartet(op, index, panel="broad", *, query=None, tense="present", boundary=None,
            audit=None, alternative=None):
    """One query per cell. Feature and distractor offsets are computed before encoding."""
    require(op in OPS and panel in ("fixed", "broad", "paired", "control")
            and type(index) is int and 0 <= index < 64, "unknown family")
    require(tense in ("present", "past") and (tense == "present" or panel == "control"),
            "price past agreement separately")
    if panel == "fixed":
        require(index == 0 and op in OPS[:8] and query is None and alternative is None,
                "immutable dense panel")
    family = f"{VERSION}/{panel}/{op}/{index}"
    # Route / setting varies across families. The fixed panel is deliberately public.
    who, place = NAMES[index % 8], PLACES[index // 8]
    other = NAMES[(index+3) % 8]
    setting = f"In {place}, {who} wrote this note. "
    words = [" red", " blue"]
    rows = []
    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
        answers = words.copy()
        factors = dict(a=a, b=b, location=place, actor=who)
        audit_required = None
        supported = True
        expected = False
        if op == "K01":
            # a changes *which* record is updated. b reverses the old/new labels.
            parts = ("A was", ("competitor", words[b]), ". B was green. Change",
                     ("evidence", " A" if a else " B"), " to", ("feature", words[1-b]),
                     ". The current color of A is")
            gold, expected = a ^ b, True
            factors.update(update=bool(a), old=b, recent=1-b)
        elif op == "K02":
            # Match frequency, lag and competing copy. Only the current ledger is valid.
            parts = ("Current list. X", ("evidence", words[b]), " Y", words[1-b],
                     ". Obsolete list. X", ("competitor", words[a ^ b]), " Y", words[1-(a ^ b)],
                     ". Repeat the current list. X")
            gold, expected = b, True
            factors.update(misleading=bool(a))
        elif op == "K03":
            singular, plural, morph = NOUNS[index % len(NOUNS)]
            distractor = NOUNS[(index+7) % len(NOUNS)][b]
            noun = (singular, plural)[a]
            frame = FRAMES[index//16]
            parts = (("noun_start", "The"), ("evidence", " "+noun), f" {frame} the",
                     ("competitor", " "+distractor))
            answers = [" is", " are"] if tense == "present" else [" was", " were"]
            gold = a
            factors.update(lemma=singular, noun=noun, attractor=distractor,
                           morpheme=morph if a else "singular", inflection=morph, frame=frame,
                           subject_number=a, distractor_number=b, tense=tense,
                           orthographic_s=noun.endswith("s"), cohort="K03-v1")
        elif op == "K04":
            name = ("Zim", "Lur", "Vek", "Pim")[index % 4] if index < 32 else other
            parts = (f"{name} means", ("evidence", words[a]), ". Dax means",
                     ("competitor", words[1-a] if b else " green"), f". Here {name} means")
            gold, expected = a, True
            factors.update(nonce=index < 32, tempting=bool(b))
        elif op == "K05":
            primary = "lookup" if index % 2 == 0 else "agreement"
            if panel == "paired":
                primary = "agreement" if primary == "lookup" else "lookup"
            require(query is None or query == primary, "additional answer needs paired bank")
            parts = ("The label is", ("evidence", words[a]), ". The",
                     ("competitor", " lamps" if b else " lamp"), " by the desk",
                     ("feature", " nearby"), ". Repeat the label" if primary == "lookup" else "")
            answers = words.copy() if primary == "lookup" else [" is", " are"]
            gold, expected = (a if primary == "lookup" else b), True
            factors.update(query=primary, lookup=a, number=b, port="feature")
        elif op == "K06":
            # A true separator is supplied by the pinned tokenizer, never guessed from punctuation.
            marker = boundary["text"] if boundary else "<boundary>"
            supported = bool(boundary and boundary.get("verified") is True and
                             boundary["kind"] in ("EOS", "BOS") and type(boundary.get("id")) is int)
            parts = ("Continue the color until a new document. Default blue. red red",
                     ("competitor", " green" if b else " red"), " red",
                     ("evidence", marker if a else "."), " Color")
            gold, expected = a, True
            factors.update(boundary=boundary["kind"] if a and boundary else "none",
                           interrupted=bool(b), suffix=" Color", boundary_id=boundary.get("id") if boundary else None)
        elif op == "K07":
            answers = [" )", " ]"]
            parts = ("Finish the brackets.", ("evidence", [" (", " ["][a]),
                     ("competitor", [" (", " ["][b]), answers[b], " ( )")
            gold, expected = a, True
            factors.update(outer=a, inner=b, recent=" )")
        elif op == "K08":
            if alternative is not None:
                require(panel == "control" and pin(alternative["prediction_receipt"]),
                        "destination forecast before separate recipient test")
                answers = list(alternative["answers"])
                require(len(answers) == 2 and len(set(answers)) == 2, "matched alternative pair")
                factors["prediction_receipt"] = alternative["prediction_receipt"]
            parts = ("Left means", ("evidence", answers[b]), ". Right means",
                     ("competitor", answers[1-b]), ". Choose", ("feature", [" left"," right"][a]),
                     ". My answer is")
            gold, expected = a ^ b, True
            factors.update(side=a, reversal=b)
        elif op == "K09":
            mid = [" M", " N"]
            parts = ("A maps to", ("evidence", mid[a]), ". B maps to", mid[1-a],
                     ". M maps to", ("competitor", words[b]), ". N maps to",
                     ("feature", words[1-b]), ". After two steps A gives")
            gold, expected = a ^ b, True
            factors.update(first=a, second=b, controls=["first_hop", "second_hop", "bypass"])
        elif op == "K10":
            item = ARTICLES[index % len(ARTICLES)][2*a+b]
            parts = ("Which indefinite article belongs before", ("evidence", " "+item),
                     "? The article is")
            answers, gold = [" a", " an"], b
            factors.update(item=item, written_vowel=a, spoken_vowel=b)
            audit_required = "pronunciation"
        elif op == "K11":
            # Reversing the map and the seen/novel status are independent of query class.
            cls = index % 2
            sym = (("circle","square"),("disk","box"))[b][cls]
            parts = ("Color rule. A disk is a circle and a box is a square. circle",
                     ("evidence", words[a]), ", square", ("competitor", words[1-a]),
                     ". Apply the rule.", ("feature", " "+sym))
            gold, expected = a ^ cls, True
            factors.update(reversed=a, novel_combination=b, shape=cls)
        else:
            tens = (1 + index % 3) + 4*b
            units = 2 + (index//3) % 7
            second = 9 - units + a
            parts = ("Add by place. Tens", ("evidence", f" {tens}"), " units",
                     ("competitor", f" {units}"), " plus", ("feature", f" {second}"),
                     ". The tens digit of the sum is")
            answers, gold, expected = [f" {tens}", f" {tens+1}"], a, True
            factors.update(carry=a, high=b, tens=tens, units=units, second=second)
        text, anchors = _ends(setting, *parts)
        # Balance displayed order across families. Semantic labels remain invariant.
        flip = (index//2) % 2
        if flip:
            answers.reverse()
        row_id = f"{family}/{a}{b}/{tense}"
        rows.append(dict(row_id=row_id, family=family, operation=op, condition=f"{a}{b}",
                         template=f"{VERSION}/{op}/{factors.get('frame','base')}",
                         source=f"{VERSION}/{who}/{place}", split="construction",
                         cluster=family, exchangeability="whole_quartet",
                         interference=[TAGS[OPS.index(op)]], text=text, anchors=anchors,
                         answers=answers, gold=gold ^ flip, label_id=row_id,
                         mode="single", nuisance={**factors, "label_flip":flip},
                         expected_mention=expected, audit_required=audit_required,
                         audit_sha=(audit or {}).get(row_id), boundary_supported=supported))
    return rows


def candidates(panel, **kwargs):
    require(panel in ("fixed", "broad"), "use separately authored fresh tests")
    ops, count = (OPS[:8], 1) if panel == "fixed" else (OPS, 64)
    return [s for op in ops for i in range(count) for s in quartet(op, i, panel, **kwargs)]


def check_grammar(spec):
    n = spec["nuisance"]
    a, b = n["subject_number"], n["distractor_number"]
    need(a in (0, 1) and b in (0, 1) and n["tense"] in ("present", "past"), "grammar_factors")
    lexicon = NOUNS
    if spec["split"] in ("validation", "challenge"):
        need(pin(spec.get("lexicon_sha")) and spec.get("reviewed_forms"), "independent_lexicon")
        lexicon = spec["reviewed_forms"]
        need(n["lemma"] not in {x[0] for x in NOUNS}, "exposed_lemma")
    forms = [x for x in lexicon if x[0] == n["lemma"]]
    need(forms and forms[0][a] == n["noun"] and any(x[b] == n["attractor"] for x in lexicon),
         "unverified_inflection")
    need(n["inflection"] == forms[0][2] and n["morpheme"] == (forms[0][2] if a else "singular")
         and n["orthographic_s"] == n["noun"].endswith("s"), "false_morphology_label")
    phrase = f"The {n['noun']} {n['frame']} the {n['attractor']}"
    pair = (" is"," are") if n["tense"] == "present" else (" was"," were")
    need(spec["text"].endswith(phrase) and spec["answers"][spec["gold"]] == pair[a]
         and set(pair) == set(spec["answers"]), "number_or_tense_mismatch")


def morphology_cells(bank):
    """Expose empty support by crossing actual tokenizer endings, length and morphology."""
    intact(bank)
    cells = {}
    for row in bank["rows"]:
        if row["operation"] == "K03" and row["support"] == "eligible":
            n = row["nuisance"]
            key = tuple(n[k] for k in ("final_token", "morpheme", "noun_token_length",
                                       "subject_number", "distractor_number", "tense"))
            cells.setdefault(key, []).append([n["lemma"], row["row_id"]])
    return [dict(factors=list(k), members=v) for k, v in cells.items()]


def vocabulary(legacy, fixed, controls, valid, confirmed, *, bias=False, grammar=()):
    """Ordered distinct head rows. 01 supplies frozen control order and allowed IDs."""
    intact(legacy)
    intact(fixed)
    require(legacy["bank"] == "legacy-v3" and fixed["bank"] == VERSION+"/fixed"
            and fixed["split"] == "construction" and fixed["model"] == legacy["model"],
            "dictionary authority")
    rows = []
    for bank in (legacy, fixed):
        for r in bank["rows"]:
            if r["support"] != "eligible" or r["operation"] == "N":
                continue
            require(all(len(p) == 1 for p in r["paths"]), "dense single tokens")
            rows.append(dict(group="legacy" if bank is legacy else "dense",
                             family=r["operation"], site=r.get("row_id",r.get("row")),
                             pair=[p[0] for p in r["paths"]]))
    for r in grammar:
        require(r["group"] == "grammar" and r["split"] == "construction",
                "public grammar competitors only")
        rows.append({k:r[k] for k in ("group","family","site","pair")})
    require(len(controls) == len(set(controls)), "duplicate control candidates")
    params = dict(rows=rows, valid_ids=valid, tokenizer=fixed["model"]["tokenizer_sha"],
                  bank=digest([legacy["bank_id"],fixed["bank_id"],grammar]),
                  model=fixed["model"], controls=controls)
    if confirmed is None:
        return params
    ordered = list(dict.fromkeys([x for r in rows for x in r["pair"]] + list(controls)))
    require(all(type(i) is int and 0 <= i < fixed["model"]["vocab_size"] for i in valid),
            "valid vocabulary")
    allowed = [x for x in ordered if type(x) is int and 0 <= x < fixed["model"]["vocab_size"]
               and x in valid]
    chosen = allowed[:160]
    require(confirmed["sha256"] == digest({k:v for k,v in confirmed.items() if k != "sha256"})
            and len(confirmed["coverage"]) == len(rows) and all(
                all(c[k] == r[k] for k in ("family","site","group","pair"))
                and c["slots"] == [chosen.index(x) if x in chosen else None for x in r["pair"]]
                for c,r in zip(confirmed["coverage"],rows)), "01 coverage mismatch")
    require(confirmed["rows"] == chosen and confirmed["bank"] == params["bank"]
            and confirmed["plus"] == chosen[:64] and confirmed["expansion"] == chosen[64:]
            and confirmed["tokenizer"] == params["tokenizer"]
            and confirmed["frozen_sha"] == digest([fixed["model"],chosen]),
            "01 vocabulary freeze mismatch")
    missing = {f"{r['family']}/{r['site']}":[x for x in r["pair"] if x not in chosen]
               for r in rows}
    # Training-path readouts are impossible for excluded or unrepresentable dense slots.
    extra = list(dict.fromkeys(x for v in missing.values() for x in v if x in allowed))
    width = fixed["model"]["width"]
    return dict(plus=chosen[:64], expansion=chosen[64:], frozen_sha=digest([fixed["model"],chosen]),
                fixed_id=fixed["bank_id"], coverage=confirmed["coverage"], missing=missing, unsupported=fixed["unsupported"], shortage=160-len(chosen),
                extra_rows=extra, extra_bytes_per_step=4*((width+int(bias))*len(extra)
                                                       + int(bias)*len(chosen)),
                ready=len(chosen)==160 and not any(missing.values()) and not fixed["unsupported"] and confirmed["frozen"] and not bias)


def capture_plan():
    return dict(v=1, version=VERSION, phase="post_update", keys=list(KEYS),
                legacy=dict(rows=248, padded=37, products=240, placeholders=32,
                            margins=dict(L=32, B=32, C=32, context=24), natural=64),
                dense=dict(rows=32, padded=128, sites={op:4 for op in OPS[:8]},
                           keys_per_site=4, readouts=8, products_per_site="all native"),
                broad=dict(rows=3072, padded=128, sites={op:256 for op in OPS},
                           bytes_cap=24000000, cadence="W0, W20 multiples and terminal"),
                dictionary=dict(plus=64, expansion=96, overlap=0))


def training_view(bank, dictionary):
    """Allowlist only the fixed, public one-token slots. No validation or held labels."""
    intact(bank)
    require(bank["bank"] == VERSION+"/fixed" and bank["split"] == "construction"
            and bank["padded"] == 128 and dictionary["ready"] and dictionary["fixed_id"] == bank["bank_id"], "fixed only")
    expected = candidates("fixed")
    require(len(bank["rows"]) == len(expected) and not bank["unsupported"], "stable fixed slots")
    for row, spec in zip(bank["rows"],expected):
        require(row["split"] == "construction" and row["support"] == "eligible"
                and all(row[k] == spec[k] for k in ("row_id","family","operation","gold","answers"))
                and (row["operation"] == "K06" or row["text_id"] == digest(spec["text"])),
                "changed dense measurement")
    fields = ("row_id", "operation", "token_ids", "valid_length", "score_q", "feature_q",
              "key_positions", "key_valid", "key_alias", "paths", "gold")
    return dict(bank_id=bank["bank_id"], layout=capture_plan()["dense"],
                dictionary=dictionary["frozen_sha"],
                rows=[{k:r[k] for k in fields} for r in bank["rows"]])


def recipient_design(specs, prediction, receipt):
    """02 nominates three destinations. 05 receives independently authored recipient contexts."""
    require(pin(receipt) and prediction["roles"] == ["promoted", "demoted", "quiet"]
            and prediction["frozen_before_reveal"] is True and prediction["receipt"] == receipt,
            "recipient seal")
    require([s["row_id"] for s in specs] == [r["row_id"] for r in prediction["rows"]]
            and len(specs) % 3 == 0, "lost destination denominator")
    for i, (s, r) in enumerate(zip(specs, prediction["rows"])):
        require(s["operation"] == "K08" and s["mode"] == "single"
                and s["split"] in ("challenge","validation") and not s.get("expected_mention")
                and s["condition"] == prediction["roles"][i%3] == r["role"]
                and s["family"] == r["family"] and pin(s["audit_sha"]),
                "recipient identity or exposure")


def recipient_parity(bank, prediction):
    intact(bank)
    for r, p in zip(bank["rows"], prediction["rows"]):
        if r["support"] == "eligible":
            require(r["paths"][r["gold"]] == [p["target"]], "recipient token drift")


def paired_templates(design, audit, index):
    """Realize 04's minimal lookup × number design. Never choose cues on observed scores."""
    need(design["pair"] == "lookup_number" and len(design["cells"]) == 8
         and all(c["joint"] for c in design["cells"]), "requires_04_minimal_joint_design")
    templates = []
    for c in design["cells"]:
        a, b = c["cues"]["A"], c["cues"]["B"]
        query = c["query"]
        require(query in ("A","B") and a in (0,1) and b in (0,1)
                and c["answer"] == design["roles"][query][2][c["cues"][query]],
                "assignment or independent answer")
        panel = "broad" if (query == "A") == (index % 2 == 0) else "paired"
        s = quartet("K05",index,panel)[2*a+b]
        role = design["roles"][query]
        values = [" red"," blue"] if query == "A" else [" is"," are"]
        require(role[0] == ("lookup" if query == "A" else "agreement"), "04 role")
        family = f"{VERSION}/paired/lookup_number/{index}"
        templates.append({**s,"family":family,"cluster":family,"cues":c["cues"],
                          "query":query,"nuisance_id":str(index),
                          "role_answers":dict(zip(role[2],values)),
                          "reverse_options":bool(s["nuisance"]["label_flip"]),
                          "audit_sha":audit[s["row_id"]]})
    return templates


def paired_support(bank):
    intact(bank)
    pairs = {}
    for r in bank["rows"]:
        pair = (r["family"],r["cues"]["A"],r["cues"]["B"])
        require(r["query"] not in pairs.setdefault(pair,{}), "duplicate role")
        pairs[pair][r["query"]] = r
    good = []
    for key, rows in pairs.items():
        if set(rows) != {"A","B"} or any(r["support"] != "eligible" for r in rows.values()):
            continue
        a,b = rows["A"],rows["B"]
        pos = a["feature_q"]
        if (pos == b["feature_q"] and a["token_ids"][:pos+1] == b["token_ids"][:pos+1]
                and set(a["answers"]).isdisjoint(b["answers"])):
            good.append(list(key))
    return dict(assignments_recorded=True, valid_joint_cells=good, unsupported_recorded=True,
                missing_pairs=[list(k) for k in pairs if list(k) not in good],
                paired_row_cost=len(bank["rows"])*bank["padded"], full_controls_required=True)
