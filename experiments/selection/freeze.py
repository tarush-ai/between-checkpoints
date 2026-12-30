"""Receipt validation and separation of blind discovery from evaluation."""

import torch

from manifest import (
    ASSAYS,
    KS,
    METHODS,
    REF,
    TASKS,
    digest,
    read,
    require,
    roster,
    sha,
    source,
    tag,
)
from runtime import D, fetch, finite, gen, idx, ten
from search import allocate, order


def opaque(p, r, n):
    return torch.randperm(n, device=D, generator=gen(*p.key, r, "blind"))


def obscure(p, r, dev, record):
    # Re-index all dense arrays and projected ranks. Exact values remain in prefix order.
    name = r + "_order"
    n = len(dev[name])
    enc = opaque(p, r, n)
    dev[name] = enc[dev[name]]
    inv = enc.argsort()
    for k in (r + "_norm", r + "_scores"):
        if k in dev:
            dev[k] = dev[k][inv]
    for k in ("nominee", "peers"):
        record[k] = enc[ten(record[k])].tolist()


def tasks(cal):
    for m in roster(cal):
        for t in TASKS:
            yield m, t, "pilot" if cal else "search"
    if cal:
        for t in ASSAYS:
            yield REF, t, "control"


def reconcile(p, root, rows, pricing, plan, ks, blind):
    # Recompute ordering, affordability, peer draw and nomination. No held bank.
    require(
        set(rows) == set(plan) == {tag(a, k) for a in METHODS for k in ks},
        "cell cross-product",
    )
    seen = {}
    for a in METHODS:
        for k in ks:
            key = tag(a, k)
            entry = rows[key]
            budget = allocate(p, pricing, a, k)
            require(plan[key] == entry["budget"] == budget, "budget drift")
            if not budget["feasible"]:
                require(
                    entry == dict(budget=budget, matched=False, status="infeasible"),
                    "free edit",
                )
                continue
            require(
                entry["status"] == "observed"
                and set(entry["selection"]) == set(p.routes)
                and entry["actual_ms"] > 0,
                "status",
            )
            v = fetch(root / (key + ".safetensors"), entry["evidence"])
            for r in p.routes:
                rec = entry["selection"][r]
                n = rec["total"]
                count = budget["counts"][r]
                rank = v[r + "_order"]
                norm = v[r + "_norm"]
                s = v.get(r + "_scores")
                exact = v[r + "_exact"]
                require(
                    (s is None) == (a == "random")
                    and len(rank) == n == len(norm)
                    and len(exact) == count == rec["count"],
                    "incomplete proposal",
                )
                finite(norm, exact, v[r + "_peer_effects"])
                if s is not None:
                    require(
                        bool(
                            (
                                torch.isfinite(s) | ((s == -torch.inf) & (norm == 0))
                            ).all()
                        ),
                        "bad scores",
                    )
                enc = opaque(p, r, n) if blind else idx(n)
                inv = enc.argsort()
                full = order(None if s is None else s[enc], p.m, r, p.key, p.single)
                require(torch.equal(enc[full], rank), "ranking mismatch")
                if (a, r) in seen:
                    require(torch.equal(rank, seen[a, r]), "prefix order")
                seen[a, r] = rank
                top = rank[exact.argsort(descending=True, stable=True)[: p.need]]
                require(top.tolist() == rec["nominee"], "nominee")
                for j, (peers, distance) in enumerate(
                    p.matched(r, inv[top], norm[enc])
                ):
                    require(
                        enc[peers].tolist() == rec["peers"][j]
                        and distance.tolist() == rec["distances"][j]
                        and torch.isin(peers, full[:count]).tolist() == rec["prior"][j],
                        "peer mismatch",
                    )
    for k in ks:
        group = [rows[tag(a, k)] for a in METHODS]
        if all(g["status"] == "observed" for g in group):
            x = ten([g["actual_ms"] for g in group], dtype=torch.float64)
            require(
                all(
                    g["matched"]
                    == (
                        pricing["stable"]
                        and bool(x.max() <= 1.05 * x.min())
                        and bool(x.max() <= 1.05 * g["budget"]["cap"])
                    )
                    for g in group
                ),
                "matching flag",
            )
        else:
            require(not any(g["matched"] for g in group), "unmatched")


def expected_inputs(book, model, task, phase):
    if phase == "control":
        return digest([book["master"], model, task, "control", 64])
    e = book["banks"][phase + "." + task]
    return digest([phase, task, e["draw"], e["files"][model]])


def seal(root, base, book, assets, cal, auth):
    files = {}
    for m, t, b in tasks(cal):
        path = root / tag(m, t, b)
        p = path / "result.json"
        rec = read(p)
        require(
            rec["identity"] == [m, t, b, assets["models"][m]["row"]["revision"]],
            "foreign revision",
        )
        if rec["status"] == "unsupported":
            require(
                cal
                and b == "pilot"
                and any(
                    book["banks"][a + "." + t]["status"] == "unsupported"
                    for a in ("pilot", "repeat")
                ),
                "unsupported",
            )
        else:
            require(
                rec["inputs"] == expected_inputs(book, m, t, b)
                and rec["plan"] == sha(path / "budget.json")
                and rec["validated"],
                "bad freeze",
            )
            for k, v in rec["entries"].items():
                if v["status"] == "observed":
                    require(
                        sha(path / (k + ".safetensors")) == v["evidence"],
                        "changed search",
                    )
        files[path.name] = sha(p)
    require(set(files) == {p.name for p in root.iterdir() if p.is_dir()}, "unknown job")
    return dict(
        files=files,
        assets=digest(assets),
        banks=digest(book),
        code=source(),
        approval=auth,
        qualifier=sha(root / "parity.json"),
        scope="calibration" if cal else "qualification",
        rules=dict(
            family=15806, dose=0.02, competent=0.5, usable=0.05, position="last", ks=KS
        ),
    )


def reopen(root, base, book, assets, cal, external):
    p = root / "seal.json"
    require(sha(p) == external, "independent seal not supplied or changed")
    old = read(p)
    require(
        digest(old) == digest(seal(root, base, book, assets, cal, old["approval"])),
        "quarantine search",
    )
    return old


def load_result(root, m, t, b):
    return read(root / tag(m, t, b) / "result.json")


def reaudit(root, assets, book, cal):
    """Reconstruct every freeze from its persisted components before release."""
    from types import SimpleNamespace

    from controls import Agree, Copy, Query
    from runtime import tick
    from search import Problem

    for m, t, b in tasks(cal):
        tick()
        folder = root / tag(m, t, b)
        rec = read(folder / "result.json")
        if rec["status"] == "unsupported":
            continue
        row = assets["models"][m]["row"]
        shape = SimpleNamespace(
            name=m,
            L=int(row["layers"]),
            H=int(row["query_heads_per_layer"]),
            U=int(row["mlp_per_layer"]),
        )
        cls = (
            {"M019": Copy, "M020": Query, "M026": Agree}[t]
            if b == "control"
            else Problem
        )
        p = cls(shape, t, None, book["master"])
        q = read(folder / "budget.json")
        require(
            q["order_seed"] == list(p.key)
            and q["routes"] == list(p.routes)
            and q["objective"] == p.mode
            and q["position"] == "last"
            and q["precision"] == "fp32",
            "contract",
        )
        require(q["pricing"]["stable"] or cal, "unstable release")
        require(rec["status"] == "finished" and len(q["exposure"]) == 64, "domain")
        reconcile(
            p,
            folder,
            rec["entries"],
            q["pricing"],
            q["plan"],
            (8,) if b == "pilot" else KS,
            b == "control",
        )
