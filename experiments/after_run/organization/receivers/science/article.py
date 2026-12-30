"""General American indefinite article continuations. Exclude ambiguous pronunciations."""

# Lists are original design inputs, not tokenizations. Lexeme pairs are cluster units.
VWORDS = """apple orange elephant animal office uncle airport actor engine accident ocean idea island egg onion instrument artist assignment army object umbrella oven artist apron opportunity explanation address eye end hourglass elephant engineer idiot error eagle accountant enemy officer image example answer article enemy expert alternative event experience airplane oak ice ax ambulance actress editor attic anchor author argument insect adventure account angle effect activity original action assistant envelope estate exercise empire invitation exam effort owner accident option olive operation orchestra audience alarm appointment afternoon astronaut astronaut outfit opponent army insect ant opera icon agreement entry access employee event object order ornament injury illness opinion inch earthquake election exception evening excuse exit instruction author audit item infection introduction interview applicant adult old empty angry eager open active ugly odd unusual ancient intelligent excellent expensive impressive American independent interesting average unforgettable important easy exciting early amazing attractive unhappy innocent accurate honest awful impossible unfortunate enormous urgent apparent available anonymous electric international obvious equal emergency annual advanced ordinary extreme online effective extra industrial elementary aggressive outdoor essential incredible elderly environmental upper absolute additional unusual automatic individual unlikely entire acceptable ideal appropriate invisible artistic uncertain agricultural elected ethical administrative alternative obvious efficient expensive academic unexpected athletic international isolated organic ultimate external emotional outstanding inexperienced attractive official original angry artificial economic awful orange elderly awkward absent aggressive excellent ambitious opposite independent urban anxious original individual overall innovative ancient artificial elderly audience agency event arrangement extension oil adventure act ad athlete area effort insult airport article estimate expert ice effort iron oven arrow alien attorney incident energy industry onion art echo auction engine inner error offer animal ability announcement advantage impact opponent analyst ear attack unusual award idea order organization obstacle increase instruction import exercise office engineer exit egg emotion island editor examination attitude uncle infant assessment issue island orchestra observation action element access ingredient accident exception egg effort exercise attic event orange actor arrest apple author aunt instrument ambulance aunt airport anchor emperor engineer album elephant issue occupation option ankle arm achievement apartment education orchestra engine excuse attractive eight amazing alternative essay image officer account explorer assistant ability actor example editor adult asset item era ankle investment empire eye official idea application engineer operator uprising invitation offer idiot illness ant opportunity athlete identification act evidence anxious unusual expensive earthquake event arrow ocean independent area interview accident energy expense earthquake idea option ulcer acid envelope insect outcome island earth origin experiment elephant offer entry orange airport access adventure arm umbrella owner operation opinion animal actor exercise obstacle economy injury oven eagle insurance orphan ugly effort office employee account ending instinct exhibit effect adventure article editor author asset injury art opportunity emperor assignment effect""".split()
CWORDS = """book pencil table house child friend student teacher worker writer doctor nurse farmer teacher driver pilot captain car train boat river mountain picture letter building company job chair cat dog bank hospital room window wall city hotel library bridge village school camera machine system person paper question flower tree gift garden store country phone clock class week year business meeting house horse hat man woman boy girl baby king queen card ball person customer team road bird teacher soldier family problem dream message sound way large small good bad beautiful modern bright simple careful serious long real high short quiet strong strange familiar private young clear hard nice famous recent natural quick dark friendly local national special single common large perfect successful traditional modern difficult different small certain possible useful major happy healthy new red black green white blue big final fresh strange powerful popular beautiful bad famous poor slow high clever wild simple soft serious smart dangerous cold closed popular skilled friendly wonderful tiny tough peaceful small familiar digital public foreign southern local regular pleasant rich full formal free strange pleasant dangerous special human young difficult small strong common similar new perfect strange valuable beautiful short important simple huge happy green right secret wise proper low normal reliable popular young direct successful great deep political modern different general second large safe single professional cultural personal major particular popular perfect small necessary good huge positive perfect scientific clever effective silent significant related certain bad real special simple interesting full private public small common fixed long clear total senior local foreign clear complete national critical recent western useful big previous obvious difficult personal serious final real beautiful strong healthy random regular medical successful young new helpful professional lovely social simple powerful central white common regional human high specific local small regular famous professional single special hard foreign different true personal high normal useful popular young real major recent independent small popular formal famous strong global famous real famous final teacher guard member worker dentist driver student lawyer neighbor parent dancer mother father sister brother teacher doctor hunter player farmer singer visitor manager director scientist child woman guest lawyer nurse friend building letter language market game dog cat house book tree flower hand picture day night rock street town phone road star class world school kitchen meal newspaper computer phone field magazine door table bed car watch team season teacher town court record place state piece report community store service family group chair plan policy line list challenge movie report statement story picture food water meeting camera question song radio garden system church restaurant card leader teacher problem train project school job plan computer camera train doctor teacher room quiet morning country office professor boat horse library guitar piano church school kitchen cup town letter restaurant patient rock wall leader nation parent girl woman driver bridge team leader month family town movie plant challenge car goal president member paper business month hand theory police record map party word worker rule lesson kitchen service station tree word song view choice doctor child question newspaper desk class bus judge mother manager voice season group teacher road standard camp book region title model building question mirror project fish night dog city chair side subject picture book product country friend""".split()
VWORDS += """acorn acre acrobat actor adaptation addition admirer administrator adventure advocate affair agency agent agreement alarm album alien alliance ambassador ambition ambulance analyst ancestor angel angle animal ankle anniversary answer apartment appeal appearance application architect argument army arrival arrow article artist aspect assistant association assumption attack attempt attitude audience author authority award axis ear economy edge effect effort egg election element elephant emergency employee employer energy engine engineer entrance episode error essay estimate evening example exchange executive exercise exhibit exit expert explanation eye illness image impact incident individual industry injury insect instrument interest interview introduction issue item objective observation occasion ocean officer operation opinion opportunity option order organization outcome owner umbrella understanding ability academy accident account achievement activity address advantage advertisement adviser afternoon age airline airport alternative amount analysis announcement applicant appointment approval area arrangement assessment assignment attack audience aunt automobile avocado eagle echo edition editor education elevator emotion enemy enterprise entertainment entry environment event examination exception experiment expression idea improvement indication information inspector instance investment invitation island obstacle office opening orange oven uncle update upper engine orchestra artist auction award accountant orchard astronaut animal author interruption adjective immigrant immigrant inventor immigrant operator observer attendant umbrella oven experiment orchestra investment instructor employer orphan ancestor explosion impulse invitation inspector outline engine entrance empty elegant excellent even eager early economic electrical ethnic entire enormous emotional essential eternal equivalent external extra experienced embarrassing edible experimental illegal ill immediate immense impatient imperfect important impressive independent indirect individual industrial inevitable informal initial innocent intelligent international internal invisible excellent ancient accurate angry artificial appropriate automatic average automatic excellent animal electrical online unusual ugly attractive orange uncertain apparent exciting expensive angry easy interesting assistant engineer ambulance alligator antelope aquarium alley apron eagle envelope angler atlas altar actress alley exit alarm ankle owl oyster otter arrow orchard ape anchor ox eggplant escalator orchestra explosion oil exhibit insult accountant earthquake inventor envelope electric eastern oyster error apple explorer island animal teacher avalanche airship arch archway apron asteroid attic author automobile avenue axe elbow emerald emperor engine erosion evening excuse eyewitness igloo iceberg illusion ink instrument office olive omelet opera orange ostrich owl umbrella umpire ankle envelope exclamation ulcer inn outsider idol orphan iguana onion airplane onion octopus iceberg elevator enzyme ivy insult oak effect interviewer incredible unavoidable unforgettable unstable extreme emotion ocean origin airport invitation economist insect update awkward awkward abstract absolute absent absurd accessible accidental active actual additional advanced afraid aggressive ambitious angry annual anxious appropriate early eastern electric electronic emotional empty enthusiastic equal essential ethical excellent expensive extra independent industrial intellectual internal international obvious old ordinary original outstanding upper urgent ugly uncertain uncomfortable underground unusual unusual accurate isolated interesting easy economic electrical excited artistic absolute imaginary icy angry extraordinary intelligent annoying unofficial embarrassing exciting edible endless entirely aggressive unusual unknown elderly enormous ancient odd amateur undercover atomic eager unhappy abundant eastern amazing unbelievable old infant exotic offensive attractive artificial electric enjoyable anonymous awkward abstract adventurous incredible experienced intelligent extreme odd independent ideal honest elderly innocent emotional ocean artistic extraordinary impressive athlete astronaut academic expert applicant eggplant ingredient alarm island athlete elbow artist arm ear astronaut echo editor ulcer issue owl envelope actor account offer ant array occasion asset edge amateur orchard example octopus output adapter agency analyst eye individual environment incident ice afternoon interview artist object embassy aim option adventure orchard idea office airport apple alley image adult student opinion ocean airport egg elephant orchestra article""".split()
CWORDS += """camel candle castle coin cow crab desk dog doll dolphin dragon duck eagle elephant fence fish flag flower fox frog game goat goose guitar hammer horse jacket key lamp laptop lion map monkey mountain mouse notebook pencil phone piano pig pillow pizza plane plate rabbit radio ring river robot school shirt shoe snake song star stone street table tiger train tree truck umbrella watch window wolf zebra ladder blanket bottle bicycle scooter cup light mirror suitcase ball basket wheel guitar drum clock toy plate bed book branch leaf frog camera doctor notebook dictionary camera telephone shelf desk pen horse backpack ship train model dolphin letter bridge computer plant leaf family teacher nurse castle captain friend river scientist sentence patient student window camera light card ring cloud valley mouse newspaper story bird stone house garden bank meeting bike house play question family village ticket test package newspaper camera market challenge hat conductor contest county crowd curtain customer damage daughter decision department design detail director doctor document door dream driver drop face fact father field figure film finger floor girl government group hand health heart hotel husband image job judge kitchen language letter life light line list machine man market member memory message minute model moment money month morning mother movie music name nature newspaper night number page paper parent party patient person phone picture place plan player point police president price problem program project question reason record report result role room school service side situation society song son state story student study system table teacher team thing thought time town tree village voice water way week wife woman word work world year young beautiful brilliant busy careful clean cold comfortable common correct creative curious dark deep different difficult dirty dry fast famous favorite final fine friendly funny general good great green happy healthy heavy high hot human kind large late light little local long loud lovely low main major modern national natural new nice normal perfect personal popular possible private public quick quiet real recent red right safe short similar simple single small social special strong successful tall traditional warm white wrong young""".split()
SILENT = """hour hourly hourglass honor honorable honored honorary honorific honest honestly honesty heir heiress heirloom heirship herb herbal herbalist herbivore honorably honorarium honoraria hourlong hourhand honorable heirless hourglass""".split()
GLIDE = """unit union university uniform user unicorn universe useful usual unique united universal utility unusual unicorn unifying useful uniform unilateral unified European euphemism eulogy eureka utopia utopian eucalyptus uranium utensil username useless usable usage uniformed unification unionist unity euphoria euphoric youthful unanimous unicycle unique ubiquitous ukulele universe unison unisex unilateral""".split()


def article_lists(panel):
    exclusions = set(
        SILENT
        + GLIDE
        + ["unusual", "upper", "honestly", "honesty", "honoraria", "youthful", "eureka"]
    )
    v = list(
        dict.fromkeys(
            w for w in VWORDS if w[0].lower() in "aeiou" and w not in exclusions
        )
    )
    c = list(
        dict.fromkeys(
            w for w in CWORDS if w[0].lower() not in "aeiou" and w not in exclusions
        )
    )
    flip = list(
        dict.fromkeys(
            x
            for x in SILENT
            if x not in ["honestly", "honesty", "honoraria", "hourhand"]
        )
    )
    gl = list(
        dict.fromkeys(x for x in GLIDE if x not in ["unusual", "youthful", "eureka"])
    )
    if panel == 2:
        return list(zip(v[-8:], c[-8:])), 0
    pairs = list(zip(flip[panel::2], gl[panel::2]))
    n = len(pairs)
    pairs += list(zip(v[:-8][panel::2], c[:-8][panel::2]))[: 128 - n]
    return pairs, n


def article_panel(w, k, panel, background, unrelated):
    pairs, exception = article_lists(panel)
    lead = ["Last night they described", "We recently noticed", "I finally saw"][panel]
    articles = ["the", "this"] if unrelated else ["an", "a"]
    # The paired noun is an answer, never revealed in the conditioning prefix.
    scenes = [
        "garden",
        "warehouse",
        "square",
        "market",
        "office",
        "town",
        "park",
        "valley",
    ]
    times = [
        "Friday",
        "Sunday",
        "Monday",
        "Wednesday",
        "Thursday",
        "Saturday",
        "Tuesday",
        "vacation",
    ]
    frames = [
        f"On {times[i % 8]} near the {scenes[i // 8 % 8]} {lead}"
        if i < 64
        else f"Near the {scenes[i // 8 % 8]} on {times[i % 8]} {lead}"
        for i in range(len(pairs))
    ]
    text = [q + " " + a for a in articles for q in frames]
    x, length = enc(text)
    right = T([vocab[" an"], vocab[" a"]], I)
    y0, wordlen = enc([" " + s for p in pairs for s in p])
    cand = y0[:, 0].view(-1, 2).repeat(2, 1)
    labels = cand.clone()
    labels[len(pairs) :] = labels[len(pairs) :].flip(1)
    # Full-string boundary check before any claim about the word.
    packed = [q + " " + s for q, pair in zip(text, pairs * 2) for s in pair]
    a, l = enc(packed)
    n0 = length.repeat_interleave(2)
    valid = (a[ar(len(a)), n0] == y0[:, 0].repeat(2)) & (l == n0 + wordlen.repeat(2))
    # A comparison is scored only if the complete tokenization factorizes exactly.
    expanded = x.repeat_interleave(2, 0)
    prefixOK = ((a[:, : x.size(1)] == expanded) | (ar(x.size(1)) >= n0[:, None])).all(1)
    suffixOK = (
        (
            a.gather(1, (n0[:, None] + ar(y0.size(1))).clamp_max(a.size(1) - 1))
            == y0.repeat(2, 1)
        )
        | (ar(y0.size(1)) >= wordlen.repeat(2)[:, None])
    ).all(1)
    valid &= prefixOK & suffixOK
    if not unrelated:
        assert (x[ar(len(x)), length - 1] == right.repeat_interleave(len(pairs))).all()
    ix = ar(len(x))
    pos = length - 1
    assert allowed[4, 64] and allowed[12, 720]
    hubs = T(json.loads(raw("assethubs"))["hubs"], I)
    hubs = hubs[eligible[hubs]]

    def live(early=64, late=720, da=0.0, db=0.0, clamp=None, base=False, manual=False):
        y = w["wte.weight"][x]
        for b in range(16):
            if b not in (4, 12) and not manual:
                y = block(w, b, y)
                continue
            if manual:
                h = explicit_heads(w, b, y)[0]
                out, p = mlp(w, b, h)
            else:
                out, p, h, *_ = block(w, b, y, record=True)
            if b not in (4, 12):
                y = out
                continue
            g = early if b == 4 else late
            assert allowed[b, g]
            v = p[ix, pos].clone()
            if b == 4:
                source0 = v.clone()
            else:
                source1 = v.clone()
            # Layer-restricted background only at the tested position. Keep all protected units live.
            if background and not base:
                hold = ~allowed[b] | t.isin(ar(1536) + 1536 * b, hubs)
                hold[g] = True
                v *= hold
            if b == 12 and clamp is not None:
                v[:, g] = clamp
            else:
                v[:, g] *= 1 - (da if b == 4 else db)
            y = out
            if manual:
                p[ix, pos] = v
                y = h + nn.linear(p, w[keys(b)[1]])
            else:
                y[ix, pos] += (v - p[ix, pos]) @ w[keys(b)[1]].T
        return y[ix, pos].double(), source0, source1

    a0, ua, ub = live()
    early, ua1, ub1 = live(da=1)
    close(ua, ua1, 1e-6)
    late, ua2, _ = live(db=1)
    close(ua, ua2, 1e-6)
    delta = ub[:, 720] - ub1[:, 720]
    cue = (delta - delta.roll(len(pairs))) / 2
    arms = [
        a0,
        early,
        late,
        live(da=1, db=1)[0],
        live(da=1, clamp=ub[:, 720])[0],
        live(clamp=ub1[:, 720])[0],
        live(da=1, clamp=ub1[:, 720] + cue)[0],
        live(clamp=ub[:, 720])[0],
        live(clamp=ub[:, 720].roll(len(pairs)))[0],
        live(da=0.5)[0],
        live(db=0.5)[0],
        live(base=True)[0],
    ]
    # Five same-block matches selected from separate calibration prefix by activation scale.
    indices = []
    for b, g in [(4, 64), (12, 720)]:
        t0, l0 = enc(["I had an", "I had a"])
        _, s0, _ = prefix(w, t0, b)
        p = s0[ar(2), l0 - 1]
        j = members[b]
        pool0 = j[(j != g) & ~t.isin(j + 1536 * b, hubs)]
        mag = p.abs().mean(0)
        peers = pool0[(mag[pool0] - mag[g]).abs().topk(5, largest=False).indices]
        indices.append(
            cat([peers, pool0[(p[0, pool0] - p[1, pool0]).abs().argmax()].view(1)])
        )
    for first, last in stack(indices).T:
        for a, b in [(1, 0), (0, 1), (1, 1)]:
            arms.append(live(first, last, a, b)[0])
    for donor in (ub[:, 720].roll(len(pairs)), ub1[:, 720].roll(len(pairs))):
        for amount in (0.5, 1.0):
            arms.append(live(da=1, clamp=ub1[:, 720].lerp(donor, amount))[0])
    audit = stack(
        [
            live(da=da, db=db, manual=True)[0]
            for da, db in [(0, 0), (1, 0), (0, 1), (1, 1)]
        ]
    )
    # Common vocab aggregate, per-item signed target, KL, TV and entropy.
    words = json.loads(raw("assetsound"))[2]
    lists = [T([vocab[" " + u] for u in group], I) for group in words]

    def metric(a):
        z = project(w, a)
        lp = z.log_softmax(-1)
        return join2(
            margin(z, labels),
            -ce(z, labels[:, 0]),
            (base.exp() * (base - lp)).sum(1),
            0.5 * (base.exp() - lp.exp()).abs().sum(1),
            -(lp.exp() * lp).sum(1),
            *[
                (z[:, v[: min(len(v), len(c))]] - z[:, c[: min(len(v), len(c))]]).mean(
                    1
                )
                for v, c in zip(lists[::2], lists[1::2])
            ],
        )

    base = project(w, arms[11]).log_softmax(-1)
    out = stack([metric(a) for a in arms])
    error = (stack([metric(a) for a in audit]) - out[:4]).abs().amax()
    assert error < 0.001 and abs(out[7] - out[0]).max() < 0.001
    additive = project(w, arms[1]) + project(w, arms[2]) - project(w, arms[0])
    actual_logits = project(w, arms[3])
    # Output curvature under an exactly additive pair of lesions, on the same candidates.
    null = join2(
        ce(additive, labels[:, 0]),
        ce(actual_logits, labels[:, 0]),
        (actual_logits - additive).std(1),
    )
    da, db, dab = out[0, :, 0] - out[1:4, :, 0]
    paired = join2(
        da,
        db,
        dab,
        dab - da - db,
        dab - da,
        dab - db,
        out[4, :, 0] - out[1, :, 0],
        out[5, :, 0] - out[0, :, 0],
        cue.double() * (1 - 2 * (ix >= len(pairs)).double()),
    )
    paired = paired.view(2, -1, 9).mean(0)
    good = cand[: len(pairs), 0] != cand[: len(pairs), 1]
    good &= valid.view(2, -1, 2).all(0).all(1)
    return dict(
        rows=out.float(),
        nonlinear=null.view(2, -1, 3).mean(0).float(),
        contrasts=paired,
        eligible=good,
        wordlen=wordlen,
        indices=stack(indices),
        error=error,
        exceptions=T(exception, I),
        phonetic=T(exception >= 32, t.bool),
    )


def article_visit(k, w, pilot=False):
    measurements = []
    parts = {}
    for panel in [2] if pilot else [0, 1]:
        for bg, task in itertools.product(range(2), repeat=2):
            record = article_panel(w, k, panel, bg, task)
            key = f"p{panel}b{bg}u{task}"
            parts.update({key + f: v for f, v in record.items()})
            v = record["contrasts"][record["eligible"]]
            se = v.std(0) / max(1, len(v)) ** 0.5
            mask = record["eligible"]
            unusual = ar(len(mask)) < record["exceptions"]
            contrasts = record["contrasts"]
            rows = record["rows"].view(len(record["rows"]), 2, len(mask), -1)
            held = rows[:, :, mask].double()
            observed = held[0] - held
            # Preserve paired distributions. A zero mean can hide disjoint alternatives.
            count = join2(v[:, 0] > 0.02, v[:, 1] > 0.02)
            counts = t.bincount(
                count[:, 0].long() * 2 + count[:, 1].long(), minlength=4
            )
            gap = held[0, :, :, 0].mean(0)
            measurements.append(
                dict(
                    arm=key,
                    n=len(v),
                    exceptions=record["exceptions"],
                    phonetic=record["phonetic"],
                    error=record["error"],
                    mean=v.mean(0),
                    competent=(gap > 0).sum(),
                    pairedOverlap=counts,
                    jointResidual=record["nonlinear"][mask].mean(0),
                    evidence=stats_ci(v),
                    ordinary=stats_ci(contrasts[mask & ~unusual]),
                    exceptional=stats_ci(contrasts[mask & unusual]),
                    controlMargin=observed[:, :, :, 0].mean((1, 2)),
                    aggregates=(observed[:4, 0, :, 5:] - observed[:4, 1, :, 5:]).mean(
                        1
                    ),
                    sideEffects=held[:12, :, :, 1:5].mean((1, 2)),
                    bounds=stack([v.mean(0) - 4.6 * se, v.mean(0) + 4.6 * se]),
                )
            )
    report(
        ("probe" if pilot else "article") + str(k),
        parts,
        "recipient",
        "factorial continuation after article",
        [1, 3, 4, 5],
        W=k,
        arms=measurements,
        heldClaim=False,
        reason="exception and frame support below the required support",
    )
    return parts


def url_test(w, k):
    g = json.loads(raw("assetgroup"))
    group = T([1536 * b + u for b, u in g["units"]], I)
    tested = group[eligible[group]]
    x, length = enc(
        [
            f"{v} http://www"
            for v in [
                "Read",
                "Open",
                "Visit",
                "Check",
                "See",
                "Follow",
                "Try",
                "Use",
                "Search",
                "Type",
                "Browse",
                "Find",
                "View",
                "Load",
                "Enter",
                "Source",
            ]
        ]
    )
    ix = ar(len(x))
    pos = length - 1
    y = w["wte.weight"][x]
    clean = []
    for b in range(16):
        y, s, *_ = block(w, b, y, record=True)
        clean.append(s[ix, pos])
    new = []
    for b in g["layers"]:
        j = members[b]
        d = w[keys(b)[1]].T[j].double()
        rank = clean[b][:8, j].abs().mean(0) * norm(d)
        new.append(j[rank.topk(int((tested // 1536 == b).sum())).indices] + 1536 * b)
    groups = [tested, cat(new)]
    outs = [y[ix, pos]]
    for units in groups:
        y = w["wte.weight"][x]
        for b in range(16):
            y, s, *_ = block(w, b, y, record=True)
            j = units[units // 1536 == b] % 1536
            y[ix, pos] -= s[ix, pos][:, j] @ w[keys(b)[1]][:, j].T
        outs.append(y[ix, pos])
    z = project(w, stack(outs).double())
    p = z.log_softmax(-1)
    return dict(
        sizes=[len(group), len(tested), len(groups[1])],
        correct=(p[:, 8:].argmax(-1) == vocab["."]).sum(1),
        kl=(p[0, 8:].exp() * (p[0, 8:] - p[:, 8:])).sum(2).mean(1),
    )
