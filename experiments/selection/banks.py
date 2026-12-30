"""Finite indexed grammar. All combinations, joins, strata, eligibility and draws live on device."""

import torch

from manifest import TASKS, digest, put, require
from runtime import D, blob, fetch, gen, idx, ten, tick
from tokenizer_gpu import BPE, concatenate, literals

# Unpriced transfer strata remain segregated from the simple-onset pool.
STRESS = {"silent_h": ["hour", "honor", "heir"], "initial_y": ["unit", "user", "union"]}
BANKS = {"pilot": 64, "repeat": 64, "search": 128, "A": 512, "B": 512}
# Each column of the lexicon is private to one bank. Closed labels, function
# words and the deliberate invariant noun are shared.
LEX = [
    (
        "John Paul Mark Jack Mary Anna Jane Rose",
        "cat dog boy girl bird horse cow friend",
        "car boat path train road bed clock rock",
        "ball book pen hat",
        "apple egg arm eye",
        "soft blue cold late",
    ),
    (
        "Mike Sam Tom Jim Kate Helen Maria Amy",
        "king queen guest poet player worker baker singer",
        "cup star card table wall desk bell coat",
        "bag cake coin phone",
        "ear event award idea",
        "deep dark warm soon",
    ),
    (
        "David Peter George James Emma Lucy Sarah Alice",
        "doctor artist teacher nurse judge writer guard driver",
        "light seat shop field floor door bank stone",
        "key ticket watch ring",
        "insect orange island animal",
        "wide happy low fast",
    ),
    (
        "Henry Daniel Robert Alex Julia Emily Laura Grace",
        "farmer painter lawyer captain soldier student manager owner",
        "park hotel house garden farm office store hill",
        "shirt gift camera brush",
        "engine eagle object elephant",
        "green slow bright old",
    ),
    (
        "Ben Bill Harry Chris Lisa Susan Linda Rachel",
        "leader dancer reader officer chef tourist hunter speaker",
        "yard hall street school bridge camp tower room",
        "map letter picture bottle",
        "angel uncle actor author",
        "gray sweet short small",
    ),
]


# Plural formation is regular in this pool. Number-invariant sheep is only a null.
def select(words, j):
    words = words.split() if isinstance(words, str) else words
    return literals(words)[j % len(words)]


def cat(*xs):
    n = next(len(x) for x in xs if torch.is_tensor(x))
    return concatenate(
        [literals([x]).expand(n, -1) if isinstance(x, str) else x for x in xs]
    )


def choose(test, a, b):
    def v(x):
        return literals([x]).expand(len(test), -1) if isinstance(x, str) else x

    a, b = v(a), v(b)
    w = max(a.size(1), b.size(1))

    def pad(x):
        return torch.nn.functional.pad(x, (0, w - x.size(1)), value=-1)

    return torch.where(test[:, None], pad(a), pad(b))


def count(x):
    return (x >= 0).sum(1)


def grammar(task, bank, template):
    b = list(BANKS).index(bank)
    names, nouns, places, objects, vowels, fill = LEX[b]
    difficult = bank == "B"
    # 256 equally weighted rows per family, each expands as +I,+N,-I,-N.
    row = idx(256 * 4)
    j = row // 4
    side = (row % 4) // 2
    null = row % 2 == 1

    def bit(i):
        return ((j >> i) & 1).bool()

    # Alternate orientation within the frozen distribution.
    flip = side.bool() ^ bit(0)
    a = select(names, j // 16)
    other = select(names, j // 16 + 1 + (j // 4) % 3)
    third = select(names, j // 16 + 4)
    first = choose(bit(1), a, other)
    second = choose(bit(1), other, a)
    obj = select(objects, j // 8)
    obj2 = select(objects, j // 8 + 1 + (j // 32) % 3)
    noun = select(nouns, j // 8)
    place = select(places, j // 4)
    strata = (j // 2) % 4
    original = None
    nuisance = {"orientation": flip.long()}
    if task == "M019":
        # I,II successors are exchanged. Cues occupy fixed distinct slots.
        cue1 = cat(" ", noun)
        cue2 = cat(" ", place)
        cue = choose(bit(1), cue1, cue2)
        left = choose(flip, obj2, obj)
        right = choose(flip, obj, obj2)
        prefix = (
            ["Notes from the archive:", "Separate entries:"]
            if difficult
            else ["Words:", "List:"]
        )[template]
        gap = cat(" ", select(fill, j // 4))
        gap2 = cat(" ", select(fill, j // 4 + 1))
        head = cat(
            prefix,
            cue1,
            " ",
            left,
            gap if difficult else "",
            cue2,
            " ",
            right,
            choose(bit(2), gap2, ""),
            cat(" ", select(fill, j // 4 + 2)) if difficult else "",
        )
        tail = ""
        original = choose(
            bit(1),
            literals([prefix]).expand(len(j), -1),
            cat(prefix, cue1, " ", left, gap if difficult else ""),
        )
        cue = choose(null, cat(" ", select(nouns, j // 8 + 1)), cue)
        target = choose(bit(1), left, right)
        foil = choose(bit(1), right, left)
        expected = choose(flip ^ bit(1), obj, obj2)
        nuisance.update(first_cue=bit(1).long(), lag=bit(2).long())
    elif task == "M026":
        subject = cat(noun, choose(flip, "s", ""))
        attract = cat(place, choose(bit(1), "s", ""))
        head = literals(["The"]).expand(len(j), -1)
        cue = cat(" ", choose(null, "sheep", subject))
        tail = cat(
            (
                [" (near the ", " that stood by the "]
                if difficult
                else [" near the ", " by the "]
            )[template],
            attract,
            ")" if difficult and template == 0 else "",
        )
        target = choose(flip, "are", "is")
        foil = choose(flip, "is", "are")
        expected = choose(count(subject) > count(noun), "are", "is")
        nuisance.update(
            plural=flip.long(),
            attractor_plural=bit(1).long(),
            congruent=(flip == bit(1)).long(),
        )
    elif task == "M023":
        verb = choose(bit(2), " gave the ", " handed the ")
        giver = choose(flip, a, other)
        if difficult:
            head = (
                cat("After ", second, " met ", first, ",")
                if template == 0
                else cat('"Welcome," said ', second, " to ", first, ". Then")
            )
        else:
            head = cat(
                first, " and ", second, [" met. Then", " arrived. Later"][template]
            )
        cue = cat(" ", choose(null, third, giver))
        tail = cat(verb, obj, " to")
        target = choose(flip, other, a)
        foil = giver
        expected = choose(flip, other, a)
        nuisance.update(giver_first=(flip == bit(1)).long(), verb=bit(2).long())
    elif task == "M031":
        left = choose(bit(2), obj, obj2)
        right = choose(bit(2), obj2, obj)
        owner = choose(bit(3), first, second)
        if difficult:
            head = (
                cat(
                    "Ledger. ",
                    second,
                    " received the ",
                    right,
                    ". ",
                    first,
                    " received the ",
                    left,
                    ".",
                )
                if template == 0
                else cat(second, ": ", right, "; ", first, ": ", left, ".")
            )
        else:
            head = cat(
                first,
                [" had the ", " held the "][template],
                left,
                " and ",
                second,
                " had the ",
                right,
                ".",
            )
        cue = choose(
            null,
            " The decision is unknown.",
            choose(flip, " They exchanged items.", " They kept their items."),
        )
        tail = cat(" Now ", owner, " has the")
        target = choose(bit(3) ^ flip, left, right)
        foil = choose(bit(3) ^ flip, right, left)
        current = choose(flip, right, left)
        remaining = choose(flip, left, right)
        expected = choose(bit(3), current, remaining)
        strata = bit(3).long() * 2 + bit(2).long()
        nuisance.update(
            exchange=flip.long(), query_first=bit(3).long(), assignment=bit(2).long()
        )
    elif task == "M027":
        # Common concrete nouns. Exceptions are outside the confirmatory pool.
        vowel = select(vowels, j // 8)
        head = literals(
            [
                (
                    ['The label read: "I saw', "She remembered finding"]
                    if difficult
                    else [
                        ["I noticed", "They saw"],
                        ["We noticed", "She found"],
                        ["He spotted", "You saw"],
                        ["They noticed", "I found"],
                    ][b]
                )[template]
            ]
        ).expand(len(j), -1)
        cue = choose(null, " the", choose(flip, " an", " a"))
        tail = ""
        target = choose(flip, vowel, obj)
        foil = choose(flip, obj, vowel)
        expected = choose(
            (vowel[:, 0, None] == ten(list(b"aeiou"))).any(1) & flip, vowel, obj
        )
        strata = j // 8 % 4
        nuisance.update(onset_pair=strata)
    elif task == "M032":
        # Paired names share the annotated gender. The first/second mention varies.
        i = (j // 16) % 8
        x = select(names, i)
        y = select(names, (i // 4) * 4 + (i + 1 + (j // 4) % 3) % 4)
        single = choose(bit(1), x, y)
        pron = choose(i < 4, "He", "She")
        head = literals(["Yesterday" if not template else "Today"]).expand(len(j), -1)
        pair = (
            cat(x, " arrived. ", y, " joined ", x) if difficult else cat(x, " and ", y)
        )
        collective = [
            "the team",
            "the committee",
            "the family",
            "the band",
            "the group",
        ][b]
        cue = cat(" ", choose(null, collective, choose(flip, pair, single)))
        tail = [" arrived.", " came in."][template]
        if difficult:
            cue = cat(
                " ",
                choose(
                    null,
                    collective + " arrived",
                    choose(flip, pair, cat(single, " arrived")),
                ),
            )
            tail = [
                ". Referring to everyone who came:",
                ". Speaking of all who arrived:",
            ][template]
        target = choose(flip, "They", pron)
        foil = choose(flip, pron, "They")
        expected = choose(flip, "They", choose(i >= 4, "She", "He"))
        strata = (i // 4) * 2 + bit(1).long()
        nuisance.update(plural=flip.long(), gender=i // 4, recency=bit(1).long())
    elif task == "M033":
        divisor = 2 + b + 5 * bit(1).long()
        q1 = 1 + (j // 4) % 9
        q2 = 1 + (q1 + (j // 36) % 8) % 9
        q = torch.where(flip, q1, q2)
        alt = torch.where(flip, q2, q1)
        num = [str(i) for i in range(100)]
        require(
            bool(((q != alt) & (divisor > 0) & (divisor * q < 100)).all()), "operands"
        )
        head = literals(
            [
                (["Compute", "Equation:"] if difficult else ["Problem:", "Divide:"])[
                    template
                ]
            ]
        ).expand(len(j), -1)
        cue = cat(" ", choose(null, "?", select(num, divisor * q)))
        tail = cat(
            " divided by " if difficult and not template else " / ",
            select(num, divisor),
            " equals" if difficult and not template else " =",
        )
        target = select(num, q)
        foil = select(num, alt)
        expected = select(num, (divisor * q) // divisor)
        strata = 2 * bit(1).long() + (q1 % 2)
        nuisance.update(
            parity=q % 2,
            divisor=divisor,
            last_digit=(q * divisor) % 10,
            last_digit_matches=((q * divisor) % 10 == q).long(),
        )
    else:
        raise ValueError(task)

    def eq(x, y):
        z = choose(torch.ones_like(null), x, y)
        w = choose(torch.zeros_like(null), x, y)
        return (z == w).all(1)

    require(
        bool(
            (
                eq(target, expected)
                & ~eq(target, foil)
                & eq(target, foil[row ^ 2])
                & eq(target, target[row ^ 1])
            ).all()
        ),
        "rule oracle",
    )
    prompt = cat(head, cue, tail)
    require(bool((prompt[::4] != prompt[2::4]).any(1).all()), "unreversed")
    bounds = torch.stack((count(head), count(head) + count(cue)), 1)
    return (
        prompt,
        (cat(" ", target), cat(" ", foil)),
        bounds,
        strata[::4],
        original,
        {k: v[::2].view(-1, 2) for k, v in nuisance.items()},
    )


def textrows(x):
    return [bytes(v for v in row if v >= 0).decode("ascii") for row in x.tolist()]


def suite(assets, stage, base, scope, master, tasks=TASKS):
    models = assets["models"]
    tok = {m: BPE(stage / m, r["policy"]) for m, r in models.items()}
    ledger = {}
    seen = {}
    review = []
    for bank, n in BANKS.items():
        if scope == "calibration" and bank not in ("pilot", "repeat"):
            continue

        for task in tasks:
            tick()
            reg = {}
            compiled = {m: [] for m in models}
            texts = []
            tables = []
            for family in (0, 1):
                x, ans, bounds, strata, original, nuisance = grammar(task, bank, family)
                rows = list(zip(textrows(x), textrows(ans[0]), textrows(ans[1])))
                candidates = [rows[i : i + 4] for i in range(0, len(rows), 4)]
                # Checks on serialized transport identities. Only within-bank repetition is allowed.
                for unit in candidates:
                    for j in range(4):
                        key = digest(unit[j][0])
                        require(
                            seen.setdefault(key, bank) == bank, "cross-bank sentence"
                        )
                support = torch.ones(len(candidates), device=D, dtype=torch.bool)
                audit = {}
                for m, codec in tok.items():
                    ok, v = codec.eligible(x, ans, bounds)
                    if original is not None:
                        loc = count(original)
                        prior = ((v["byte_end"] <= loc[:, None]) & v["mask"]).sum(1)
                        # First occurrence and final cue must have identical segmentation.
                        pos = idx(128)[None, :]
                        i = v["span"][:, 0:1]
                        length = v["span"][:, 1:] - i
                        a = v["ids"].gather(1, (pos + i).clamp_max(127))
                        b = v["ids"].gather(1, (pos + prior[:, None]).clamp_max(127))
                        ok &= ((a == b) | (pos >= length)).all(1) | (
                            idx(len(ok)) % 2 == 1
                        )
                    ok = ok.view(-1, 4).all(1)
                    audit[m] = {
                        "accepted": int(ok.sum()),
                        "rejected": idx(len(ok))[~ok].tolist(),
                    }
                    support &= ok
                    compiled[m].append(
                        {k: z.view(len(ok), 4, *z.shape[1:]) for k, z in v.items()}
                    )
                good = idx(len(support))[support]
                opposite = idx(len(support)) % 2
                group = strata * 2 + opposite
                valid = bool(support.double().mean() >= 0.8) and bool(
                    torch.isin(group.unique(), group[support].unique()).all()
                )
                reg[str(family)] = dict(
                    audit=audit,
                    common=good.tolist(),
                    valid=valid,
                    candidates=candidates,
                    strata=strata.tolist(),
                    nuisance={k: v.tolist() for k, v in nuisance.items()},
                )
                tables.append(good + len(candidates) * family)
                texts += candidates
            record = base / bank / task
            h = put(record / "eligibility.json", reg)
            if not all(v["valid"] for v in reg.values()):
                ledger[bank + "." + task] = {"status": "unsupported", "eligibility": h}
                continue
            g = gen(master, bank, task, "draws")
            fam = torch.randint(2, (n,), device=D, generator=g)
            picks = torch.where(
                fam.bool(),
                *(
                    pool[torch.randint(len(pool), (n,), device=D, generator=g)]
                    for pool in reversed(tables)
                ),
            )
            chosen = [texts[i] for i in picks.tolist()]
            # Canonicalize reversed duplicates before unique-key diagnostics.
            semantic = [digest(sorted([unit[:2], unit[2:]])) for unit in chosen]
            frozen = {
                "bank": bank,
                "task": task,
                "draw": list(range(n)),
                "key": picks.tolist(),
                "semantic": semantic,
                "nuisance": {k: v[picks % 256].tolist() for k, v in nuisance.items()},
                "template": fam.tolist(),
                "rows": chosen,
                "eligibility": h,
            }
            for j in torch.randperm(
                n, device=D, generator=gen(master, "audit", bank, task)
            )[:32].tolist():
                review.append(
                    [
                        digest([master, "review", task, bank, j]),
                        [[z[0], sorted(z[1:])] for z in chosen[j]],
                    ]
                )
            files = {}
            for m, t in compiled.items():
                data = {k: torch.cat([u[k] for u in t], 0)[picks] for k in t[0]}
                require(
                    torch.equal(data["choice"][:, 0], data["choice"][:, 2].flip(-1))
                    and torch.equal(data["choice"][:, ::2], data["choice"][:, 1::2]),
                    "label drift",
                )
                files[m] = blob(record / (m + ".safetensors"), data)
            ledger[bank + "." + task] = dict(
                status="ready",
                draw=put(record / "draw.json", frozen),
                files=files,
                eligibility=h,
            )
    order = torch.randperm(
        len(review), device=D, generator=gen(master, "review")
    ).tolist()
    return {
        "banks": ledger,
        "review": put(base / "review.json", [review[j] for j in order]),
        "master": master,
        "scope": scope,
    }


def load(base, book, model, bank, task):
    from manifest import read, sha

    p = base / bank / task
    entry = book["banks"][bank + "." + task]
    require(
        entry["status"] == "ready"
        and sha(p / "draw.json") == entry["draw"]
        and sha(p / "eligibility.json") == entry["eligibility"],
        "input lock",
    )
    r = read(p / "draw.json")
    n = BANKS[bank]
    require(
        r["bank"] == bank and r["task"] == task and r["draw"] == list(range(n)),
        "draw order",
    )
    d = fetch(p / (model + ".safetensors"), entry["files"][model])
    require(
        d["ids"].shape == (n, 4, 128)
        and torch.equal(d["mask"], idx(128) < d["length"][..., None]),
        "mask",
    )
    return tuple(d[k].flatten(0, 1) for k in ("ids", "mask", "choice"))
