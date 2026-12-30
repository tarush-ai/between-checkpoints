"""Sender, host without its write, then full suffix. Bits 000 = old, 111 = new."""
from itertools import product

import torch as t

from . import clean, scores
from .edits import matched_norm
from .guard import require, on_device, finite


def support(anchor, hybrid, labels, competent=True):
    """Reference is the host's own null, never the occupied hybrid."""
    on_device(anchor.device, hybrid, labels)
    require(anchor.shape == hybrid.shape and anchor.ndim == 2 and labels.shape[1] >= 2,
            "hybrid dimensions")
    p, q = scores.distribution(anchor), scores.distribution(hybrid)
    a, b = p.gather(1, labels[:, :2]), q.gather(1, labels[:, :2])
    kl = (p.exp() * (p-q)).sum(-1)
    gap = (a-b).abs()
    pref = (a[:, 0] > a[:, 1]) & (b[:, 0] > b[:, 1])
    passed = (kl < .5) & (gap < 1).all(1)
    return dict(kl_host_to_hybrid=kl, option_errors=gap, competent=pref,
                admitted=passed & pref if competent else passed)


def alignment(left, right, mask):
    """Fit only on independently assigned calibration rows, identity regularization."""
    on_device(left.device, right, mask)
    require(mask.dtype == t.bool and mask.any() and left.shape == right.shape, "alignment bank")
    a, b = left[mask].double(), right[mask].double()
    gram = a.T @ b
    reg = (a.square().sum() + b.square().sum()) / (2 * a.shape[1])
    u, _, vh = t.linalg.svd(gram + reg*t.eye(a.shape[1], device=a.device, dtype=a.dtype))
    return u @ vh


def capture(state, bank, layer, unit, site, peer):
    port = (layer, "boundary")
    result = clean.forward(state, bank, capture=[port, (layer, "product")])
    pos = bank["sites"][site]
    x = result["trace"][port]
    values = clean.rows(result["trace"][layer, "product"], pos)
    writer = state["weights"][f"blocks.{layer}.ff_out.weight"].T
    require(peer != unit and all(0 <= i < len(writer) for i in (unit, peer)), "matched peer")
    v = values[:, unit, None] * writer[unit]
    other = values[:, peer, None] * writer[peer]
    background = inject(x, pos, -v)
    return background, v, other, result["logits"]


def inject(x, pos, v):
    y = x.clone()
    y[t.arange(len(x), device=x.device), pos] += v
    return y


def delta(a, b):
    return {k: a[k]-b[k] for k in ("margin", "spared", "logp", "probability", "successor_logp",
                                    "vocabulary_logp") if k in a}


def factorial(states, bank, *, layer, unit, site, peer, controls, full=False,
              require_preference=True, tolerance=1e-4):
    require(len(states) == 2 and 0 < tolerance <= .0002, "factorial policy")
    a, b = states
    require(a["history"] == b["history"] and a["step"] < b["step"] and
            a["heads"] == b["heads"] and a["layers"] == b["layers"], "ordered same history")
    require(0 <= layer < a["layers"], "factorial port")
    on_device(bank["ids"].device, states, controls)
    require(controls["peer_matched"] is True and controls["receipt"], "control matching")
    sources = [capture(s, bank, layer, unit, site, peer) for s in states]
    labels, pos = scores.labels(bank), bank["sites"][site]
    successor = bank.get("successor")
    target = labels[:, 0] if successor is None else successor

    def evaluate(suffix, x):
        return clean.suffix(states[suffix], bank, x, layer+1)["logits"]

    def summary(z):
        return scores.read(z, labels, successor, full)

    native = [summary(entry[3]) for entry in sources]
    null = {(h, u): evaluate(u, sources[h][0]) for h, u in product(range(2), repeat=2)}
    zero = {f"{h}{u}": summary(z) for (h, u), z in null.items()}
    checks, arms, errors = {}, {}, {}
    good = t.ones_like(pos, dtype=t.bool)
    if require_preference:
        good &= (native[0]["margin"] > 0) & (native[1]["margin"] > 0)
    native_ok = good.clone()
    for (h, u), z0 in null.items():
        key = f"{h}{u}"
        checks[key] = support(null[h, h], z0, labels, require_preference)
        good &= checks[key]["admitted"]
        for s in (0, 1):
            name = str(s)+key
            z = evaluate(u, inject(sources[h][0], pos, sources[s][1]))
            occupied = summary(z)
            arms[name] = dict(absolute=occupied, null=key, incremental=delta(occupied, zero[key]),
                              movement=scores.movement(z, z0, target, full))
            if s == h == u:
                errors[name] = scores.parity(sources[h][3], z, atol=tolerance)
                require(errors[name]["passed"], "native add-back mismatch")
                if not full:
                    errors[name] = dict(worst=errors[name]["worst"], passed=errors[name]["passed"])
    for cell in arms.values():
        cell["absolute_change"] = delta(cell["absolute"], arms["111"]["absolute"])
        cell["contribution_change"] = delta(cell["incremental"], arms["111"]["incremental"])

    # Active controls all use the same recipient and suffix as 111.
    host, v, other, _ = sources[1]
    random = controls["random"]
    nuisance = controls["nuisance"]
    require(random.shape == nuisance.shape == v.shape, "control dimensions")
    finite(v, random, nuisance)
    # An inactive peer cannot be a length match. Preserve the row and flag the gap.
    peer_norm = other.norm(dim=-1, keepdim=True)
    peer_ok = (peer_norm[:, 0] > 0) & (v.norm(dim=-1) > 0)
    match = other * v.norm(dim=-1, keepdim=True) / peer_norm.masked_fill(peer_norm == 0, 1)
    vectors = dict(peer=match, random=matched_norm(random, v), nuisance=matched_norm(nuisance, v),
                   reversed=-v, half=.5*v, plus=.001*v, minus=-.001*v)
    if "opposite" in bank:
        flip = bank["opposite"]
        scores.indices(flip, len(pos))
        require((labels[flip, :2] == labels[:, :2].flip(1)).all() and
                (flip[flip] == t.arange(len(pos), device=pos.device)).all() and
                (bank["family"][flip] == bank["family"]).all(), "number reversal")
        vectors.update(opposite=v[flip], opposite_old=sources[0][1][flip])
    active = {}
    for name, vector in vectors.items():
        z = evaluate(1, inject(host, pos, vector))
        outcome = summary(z)
        active[name] = dict(absolute=outcome, incremental=delta(outcome, zero["11"]),
                            contribution_change=delta(outcome, arms["111"]["absolute"]))
    aligned = {}
    if "rotation" in controls:
        require(controls["fit_disjoint"] is True, "alignment exposure")
        r = controls["rotation"].double()
        eye = t.eye(host.shape[-1], device=r.device, dtype=r.dtype)
        require(r.shape == eye.shape and ((r.T @ r-eye).abs() < 1e-6).all(), "rotation")
        for h, u, rotation in ((0, 1, r), (1, 0, r.T)):
            bg = (sources[h][0].double() @ rotation).to(host)
            signal = (sources[h][1].double() @ rotation).to(v)
            z0 = evaluate(u, bg)
            z = evaluate(u, inject(bg, pos, signal))
            aligned[f"{h}{u}"] = dict(support=support(null[h, h], z0, labels, require_preference),
                                       null=summary(z0), absolute=summary(z),
                                       incremental=delta(summary(z), summary(z0)))
    return dict(clean=native, null=zero, cells=arms, active=active, aligned=aligned,
                family=bank.get("family"), opposite=bank.get("opposite"),
                steps=[a["step"], b["step"]], require_preference=require_preference,
                hybrid=checks, native_ok=native_ok, supported=good, peer_supported=peer_ok,
                addback=errors, direction="occupied minus null and change from 111",
                scope=dict(layer=layer, unit=unit, site=site, peer=peer))


def grammar(cube, pairs):
    """Convert explicit singular/plural pairs to family × number × coordinate rows."""
    on_device(pairs.device, cube)
    require(pairs.ndim == 2 and pairs.dtype == t.long and pairs.shape[1] == 2
            and cube["require_preference"] and cube["opposite"] is not None, "number pairs")
    n = len(cube["supported"])
    require(pairs.numel() == n and (pairs.flatten().sort().values ==
            t.arange(n, device=pairs.device)).all(), "complete original denominator")
    family = cube["family"][pairs[:, 0]]
    require((cube["opposite"][pairs[:, 0]] == pairs[:, 1]).all() and
            family.unique().numel() == len(family), "one independent pair per family")
    opts = cube["clean"][0]["labels"][pairs]
    require(opts.shape[-1] >= 4 and (opts[:, 0, :4] == opts[:, 1, [1, 0, 3, 2]]).all(),
            "present and past must both reverse")
    old, new = cube["cells"]["000"], cube["cells"]["111"]
    repairs = [cube["cells"][key] for key in ("011", "101", "110")]

    def changes(field, name):
        return t.stack([r[field][name][pairs] for r in repairs], -1)

    rivals = ("random", "peer", "nuisance", "reversed", "opposite", "opposite_old")
    return dict(family=family, steps=cube["steps"], scope=cube["scope"],
                deficit=(old["incremental"]["margin"] - new["incremental"]["margin"])[pairs],
                supported=cube["supported"][pairs], active_supported=cube["peer_supported"][pairs],
                gain=changes("contribution_change", "margin"),
                absolute=changes("absolute_change", "margin"),
                spare=changes("absolute_change", "spared"),
                active=t.stack([cube["active"][k]["contribution_change"]["margin"][pairs]
                                for k in rivals], -1))

def reentry(cubes, dates, connected, *, floor=.02, error=0.):
    """Follow the 000 reference and its 001 suffix-only substitution on one fixed host.
    Use separate arrays for each label. A return needs two supported consecutive visits.
    """
    on_device(dates.device, cubes, connected)
    require(cubes and len(cubes) == len(dates) and (dates.diff() > 0).all()
            and connected.shape == dates.shape and connected.dtype == t.bool
            and 0 <= error <= floor/5, "clock or precision")
    first = cubes[0]
    require(all(c["steps"][0] == first["steps"][0] and c["scope"] == first["scope"]
                and c["require_preference"] and first["family"] is not None
                and t.equal(c["family"], first["family"])
                and t.equal(c["clean"][0]["labels"], first["clean"][0]["labels"])
                and t.equal(c["cells"]["000"]["incremental"]["margin"],
                            first["cells"]["000"]["incremental"]["margin"])
                for c in cubes), "fixed recipient and message")
    require(t.equal(dates, dates.new_tensor([c["steps"][1] for c in cubes])), "visit mismatch")
    x0 = first["cells"]["000"]["incremental"]["margin"]
    x = t.stack([x0]+[c["cells"]["001"]["incremental"]["margin"] for c in cubes])
    ok = t.stack([first["hybrid"]["00"]["admitted"]]+[
        c["hybrid"]["01"]["admitted"] & c["hybrid"]["00"]["admitted"] for c in cubes])
    high, low = (x > floor+error) & ok, (x <= floor-error) & ok
    # Adjacent high, low, high, high is the historical rule. No interpolation.
    bridge = connected.unfold(0, 3, 1).all(-1) if len(cubes) >= 3 else connected[:0]
    event = high[:-3] & low[1:-2] & high[2:-1] & high[3:] & bridge[:, None]
    return dict(value=x, supported=ok, event=event, connected=connected,
                anchor=first["steps"][0], dates=dates, return_dates=dates[1:-1])
