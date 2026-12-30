"""Functional edits. A dose of one replaces, zero preserves, minus one reflects."""
from decimal import Decimal, InvalidOperation
import math

import torch as t

from . import clean, scores
from .guard import finite, on_device, require, Unsupported


def dose(text):
    try:
        require(isinstance(text, str) and text.strip() == text and "_" not in text, "decimal dose")
        d = Decimal(text)
        value = float(d)
        require(math.isfinite(value) and (not d or value != 0), "dose range")
        return value
    except InvalidOperation as exc:
        raise ValueError("decimal dose") from exc


def selection(bank, edit):
    if edit["site"] == "all":
        return bank["valid"]
    pos = bank["sites"][edit["site"]]
    return t.zeros_like(bank["valid"]).scatter_(1, pos[:, None], True)


def project(v, axis):
    finite(v, axis)
    require(axis.shape[-1] == v.shape[-1] and (axis.norm(dim=-1) > 0).all(), "projection axis")
    u = axis / axis.norm(dim=-1, keepdim=True)
    return (v*u).sum(-1, keepdim=True) * u


def matched_norm(v, like):
    finite(v, like)
    n = v.norm(dim=-1, keepdim=True)
    require((n > 0).all(), "zero direction")
    return v * (like.norm(dim=-1, keepdim=True) / n)


def replacement(edit, original, operands):
    kind = edit["kind"]
    if kind == "zero":
        return t.zeros_like(original)
    obj = operands[edit["operand"]]
    require(obj["receipt"], "unattributed operand")
    if kind in ("mean", "donor"):
        require(obj["independent"] is True and obj["same_site"] is True and
                obj["source_family_disjoint"] is True, "replacement leakage")
        if kind == "donor":
            require(obj["matched"] is True, "unmatched donor")
    v = obj["value"]
    finite(original, v)
    require(v.dtype == original.dtype, "operand dtype")
    if kind == "projection":
        return project(original, v)
    if kind == "mean":
        require(v.shape == original.shape[1:] or v.shape == original.shape, "held mean shape")
        return v.expand_as(original)
    require(v.shape == original.shape, "replacement alignment")
    if kind in ("donor", "clamp"):
        return v
    if kind == "add":
        return original + v
    if kind == "norm":
        return matched_norm(v, original)
    raise Unsupported(f"edit {kind}")


def operator(state, bank, program, operands, multiplier=1.):
    """No in-place mutation of a model, bank, or donor. Each program is one joint arm."""
    on_device(bank["ids"].device, operands)
    steps = {}
    for spec in program:
        layer, port = spec["layer"], spec["port"]
        require(type(layer) is int and 0 <= layer < state["layers"], "unavailable layer")
        dest = "mlp" if port == "contribution" else port
        steps.setdefault((layer, dest), []).append(spec)
    pending = set(steps)
    products = {}

    def apply(layer, port, value):
        key = (layer, port)
        pending.discard(key)
        out = value
        for edit in steps.get(key, ()):
            mask = selection(bank, edit)
            amount = multiplier * dose(edit["dose"])
            addr = edit.get("indices")
            if edit["port"] == "contribution":
                require(addr and len(set(addr)) == len(addr), "contributing writers")
                w = state["weights"][f"blocks.{layer}.ff_out.weight"]
                require(all(0 <= j < w.shape[1] for j in addr), "writer index")
                current = products[layer][mask][:, addr] @ w[:, addr].T
            else:
                current = out[mask]
                if addr is not None:
                    require(addr and len(set(addr)) == len(addr) and
                            all(0 <= j < current.shape[1] for j in addr), "edit address")
                    current = current[:, addr]
            target = replacement(edit, current, operands)
            require(current.shape == target.shape, "edit dimensions")
            if amount == 0:
                continue
            change = amount * (target-current)
            changed = target if amount == 1 else current + change
            out = out.clone()
            if edit["port"] == "contribution":
                out[mask] = out[mask] + change
            elif addr is None:
                out[mask] = changed
            else:
                patch = out[mask]
                patch[:, addr] = changed
                out[mask] = patch
        if port == "product" and any(s["port"] == "contribution"
                                     for s in steps.get((layer, "mlp"), ())):
            products[layer] = out
        return out

    return apply, pending


def run(state, bank, program, operands, multiplier=1., capture=()):
    require(program, "empty lesion")
    hook, pending = operator(state, bank, program, operands, multiplier)
    out = clean.forward(state, bank, hook, capture)
    require(not pending, "unknown edit port")
    return out


def compare(state, bank, programs, operands, *, full=False, diagnostics=False, probes=()):
    require(programs, "no edit arms")
    capture = {(p["layer"], p["port"]) for p in probes}
    if diagnostics:
        capture.update((e["layer"], "boundary") for arm in programs.values() for e in arm)
    native = clean.forward(state, bank, capture=capture)
    intact = clean.summarize(native, bank, full)
    y = bank.get("successor")
    if y is None:
        y = intact["labels"][:, 0]
    arms = {}
    for name, program in programs.items():
        sham = run(state, bank, program, operands, 0.)
        require(t.equal(sham["logits"], native["logits"]) and
                t.equal(sham["hidden"], native["hidden"]), "zero-dose identity")
        changed = run(state, bank, program, operands, capture=capture)
        edited = clean.summarize(changed, bank, full)
        impact = scores.movement(native["logits"], changed["logits"], y, full)
        absent = all(e["kind"] == "zero" and dose(e["dose"]) == 1 for e in program)
        arms[name] = dict(edited=edited, effects=impact, scope=program, is_no_message=absent,
                          probes=clean.probe_values(changed, bank, probes),
                          margin_gain=intact["margin"] - edited["margin"], zero_identity=True)
        if diagnostics:
            from .alternatives import decompositions
            arms[name]["controls"] = decompositions(state, bank, native, changed, program, operands, y, full)
    return dict(clean=intact, probes=clean.probe_values(native, bank, probes),
                arms=arms, direction="intact minus edited",
                no_message="edited only for pure unit-dose zero lesions")
