"""CUDA numerical controls."""

from types import SimpleNamespace

import torch

from decision import classify, compare, point_frontier, yield_range
from held import arms
from inference import estimate, flags, independent_flags, tables
from manifest import FAMILY, TASKS, digest, keyed, require
from runtime import D, finite, idx, ten
from search import Problem, activation, allocate, objective, order


def reject(fn):
    try:
        fn()
    except (ValueError, KeyError):
        return
    raise AssertionError("invalid case accepted")


def reference_fixture():
    v = torch.ones((512, 2, 2, 10), device=D, dtype=torch.float64)
    v[:, :, 0, 2] = 0.88
    y, _ = flags(v)
    require(bool((y == ten([True, True, False, True, False])).all()), "reference")
    require(torch.equal(y, independent_flags(v)), "independent indicators")
    return v


def suite():
    tamper_tests()
    v = reference_fixture()
    for sl, value in [
        ((slice(None), slice(None), 1, 2), 0.8),
        ((slice(None), slice(None), 0, slice(3, 5)), 0.87),
        ((slice(None), 0, 0, 2), 1.0),
        ((slice(None), slice(None), 0, 2), 1.12),
    ]:
        x = v.clone()
        x[sl] = value
        require(not bool(flags(x)[0][:, 1].any()), "sham, benefit, matched or null")
    x = v.clone()
    x[:, 1, 0, :] -= 2
    require(bool((flags(x)[0] == ten([0, 1, 0, 0, 0])).all()), "sign or competence")
    x = torch.zeros_like(v)
    x[:, :, 0, 2] = -0.02
    require(bool((flags(x)[0] == ten([0, 1, 0, 0, 0])).all()), "exact floor or tie")
    x[:, :, 1, 2] = -0.02
    require(not bool(flags(x)[0].any()), "null damage")
    x = v.clone()
    x[:, :, 0, 2] = 1
    x[:, :, 1, 2] = 0
    require(not bool(flags(x)[0][:, 1].any()), "null only")
    reject(lambda: flags(v[:-1]))
    for i, num in [(1, 0), (3, float("nan")), (5, 2), (9, 0)]:
        x = v.clone()
        x[0, 0, 0, i] = num
        reject(lambda x=x: flags(x))
    tab = tables()
    require(FAMILY == 3 * (19 + 2 * 18) * 7 * 2 * 5 + 2 * 19 * 7 * 2 * 2 * 4, "family")
    a = tab[0.05, FAMILY]
    counts = ten([0, 1, 26, 256, 511, 512])
    finite(a[counts])
    require(
        bool(
            torch.isclose(
                a[-1],
                ten(0.05 / (2 * FAMILY), dtype=torch.float64) ** (1 / 512),
                rtol=0,
                atol=1e-11,
            )
        ),
        "endpoint",
    )
    y = flags(v)[0]
    z = ~y
    require(
        torch.equal(estimate(y, a, z), -estimate(z, a, y)[:, [0, 2, 1]]),
        "paired reversal",
    )
    require(bool((estimate(y, a, y)[:, 1] < -0.025).all()), "fixed missing allocation")
    reject(lambda: estimate(y.float(), a))
    reject(lambda: keyed([{"id": "b"}, {"id": "a"}], ["id"], [("a",), ("b",)]))
    reject(lambda: keyed([{"id": "a"}] * 2, ["id"], [("a",), ("a",)]))
    reject(lambda: keyed([{"id": "a"}], ["id"], [("b",)]))
    require(digest(["A", 1]) != digest(["B", 1]), "panel identity")
    for k in (1, 19, 20, 21, 239, 240, 241, 29052):
        dates = idx(k + 1)
        for stride in (20, 240):
            saved = dates[(dates % stride == 0) | (dates == k)]
            require(
                len(saved) == 1 + (k + stride - 1) // stride and int(saved[-1]) == k,
                "nested stride",
            )
    m = SimpleNamespace(H=4, U=512, L=6, name="fixture")
    p = Problem(m, "test", None, 0)
    for r in p.routes:
        rank = order(None, m, r, p.key)
        require(len(rank.unique()) == len(rank), "distinct")
        q = 4 * (rank[:8] // (m.H if r == "head" else m.U)) // m.L
        require(bool(((q[:, None] == idx(4)).sum(0) == 2).all()), "quartile")
        peers, dist = p.peers(r, 1, idx(len(rank)).float())
        require(
            1 not in peers and len(peers.unique()) == 2 and bool((dist >= 0).all()),
            "peer",
        )
    pricing = dict(
        tariff=dict(
            random=1.0,
            activation=2.0,
            attribution=100.0,
            identity=1.0,
            selection=6.0,
            head=1.0,
            unit=1.0,
        )
    )
    for k in (4, 8, 16):
        require(
            allocate(p, pricing, "random", k)["counts"] == {"head": k, "unit": k},
            "random prefix",
        )
        require(
            not allocate(p, pricing, "attribution", k)["feasible"], "free candidate"
        )
        require(
            allocate(p, pricing, "activation", k)["counts"]["unit"] == k - 1, "floor"
        )
    u = ten([2.0, 1.0, -2.0, 1.0]).view(4, 1, 1)
    require(
        bool(
            (activation(u, "core") > 0).all()
            and (activation(u * 0, "core") == -torch.inf).all()
            and objective(u.squeeze(), "core") == -1
        ),
        "proposal sign",
    )
    reject(
        lambda: arms(m, {"selection": {"head": {"nominee": [0], "peers": [[0, 1]]}}})
    )
    sizes = (len(TASKS), 2)
    live = torch.ones(sizes, device=D, dtype=torch.bool)
    empty = ~live
    deltas = ten([0.20, 0.1, 0.3]).expand(7, 2, 3, 3).clone()
    cost = dict(
        independently_verified=True,
        matched_policy=True,
        simultaneous_coverage=0.975,
        block_receipt="fixture",
        weights=1,
        state=1,
        data=1,
        replay=1,
        coverage=1,
        lifecycle_usd=[2, 3],
        physical_tb=[2, 3],
        date_usd=[2, 3],
    )
    cheaper = cost | dict(lifecycle_usd=[1, 1], physical_tb=[1, 1], date_usd=[1, 1])
    require(
        compare(deltas, live, empty, live, cheaper, cost) == "strict", "non-Dolma win"
    )
    require(
        compare(deltas, live, empty, live, cheaper | dict(replay=0), cost)
        == "unresolved",
        "restart",
    )
    require(compare(deltas, live, empty, live, None, cost) == "unresolved", "missing")
    deltas[1, 0, 0] = ten([-0.2, -0.3, -0.1])
    require(compare(deltas, live, empty, live, cheaper, cost) == "tradeoff", "tradeoff")
    same = estimate(y, a, y)[[0, 3, 4]].expand(7, 2, 3, 3)
    require(
        compare(same, live, live, empty, cheaper, cost) == "unresolved", "uncertainty"
    )
    panel = ten([0.8, 0.6, 0.9]).expand(7, 2, 3, 3).clone()
    panel[0, 0, 0] = torch.nan
    hit, fail = classify(panel, live)
    require(not bool((hit[0] | fail[0]).any()), "missing panel")
    require(
        point_frontier({"challenger": ten([2, 2]), "dolma": ten([1, 1])})
        == ["challenger"],
        "point frontier",
    )
    require(yield_range(ten(1), ten(1), None) is None, "missing denominator")
    return dict(
        status="passed",
        family=FAMILY,
        counts=counts.tolist(),
        lower=a[counts].tolist(),
        device=torch.cuda.get_device_name(0),
    )


def tamper_tests():
    """Persist an internally consistent rank fixture, then alter independent fields."""
    from copy import deepcopy
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from freeze import reconcile
    from manifest import METHODS
    from runtime import blob
    from search import schedule

    model = SimpleNamespace(name="fixture", L=8, U=8, H=4)
    p = Problem(model, "test", None, 37)
    pricing = dict(
        stable=True,
        tariff=dict(
            random=1.0,
            activation=1.0,
            attribution=1.0,
            identity=1.0,
            selection=6.0,
            head=1.0,
            unit=1.0,
        ),
    )
    plan = schedule(p, pricing, (8,))
    with TemporaryDirectory() as name:
        root = Path(name)
        rows = {}
        for a in METHODS:
            label = a + ".8"
            v = {}
            rec = {}
            for r, w in (("unit", model.U), ("head", model.H)):
                n = model.L * w
                scores = None if a == "random" else idx(n).float()
                norm = idx(n).float() + 1
                rank = order(scores, model, r, p.key)
                j = int(rank[7])
                peer, dist = p.peers(r, j, norm)
                rec[r] = dict(
                    count=8,
                    total=n,
                    nominee=[j],
                    peers=[peer.tolist()],
                    distances=[dist.tolist()],
                    prior=[torch.isin(peer, rank[:8]).tolist()],
                )
                v.update(
                    {
                        r + "_order": rank,
                        r + "_norm": norm,
                        r + "_exact": idx(8).float(),
                        r + "_peer_effects": idx(2).float(),
                    }
                )
                if scores is not None:
                    v[r + "_scores"] = scores
            rows[label] = dict(
                status="observed",
                matched=True,
                budget=plan[label],
                actual_ms=24.0,
                selection=rec,
                evidence=blob(root / (label + ".safetensors"), v),
            )

        def check(x):
            return reconcile(p, root, x, pricing, plan, (8,), False)

        check(rows)
        reject(lambda: check({}))
        for field in ("count", "nominee", "peers", "distances", "prior"):
            changed = deepcopy(rows)
            sel = changed["activation.8"]["selection"]["head"]
            sel[field] = 0 if field == "count" else [[-1]]
            reject(lambda changed=changed: check(changed))
        changed = deepcopy(rows)
        changed["random.8"]["budget"]["cap"] = 1
        reject(lambda changed=changed: check(changed))
        changed = deepcopy(rows)
        changed["attribution.8"]["evidence"] = "0" * 64
        reject(lambda changed=changed: check(changed))
        changed = deepcopy(rows)
        changed["random.8"]["matched"] = False
        reject(lambda changed=changed: check(changed))
