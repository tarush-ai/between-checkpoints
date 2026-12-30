"""Task and substrate rules. Missing history is never assigned a numeric cost."""

import torch

from manifest import require
from runtime import finite, ten


def classify(panels, positive, prevalence=0.05):
    # [task, panel, C/Uh/Uu, point/lower/upper]
    require(panels.shape == (7, 2, 3, 3) and panels.is_cuda, "task layout")
    good = panels[:, :, :, 1] > ten([0.50, prevalence, prevalence], dtype=torch.float64)
    bad = panels[:, :, :, 2] < ten([0.50, prevalence, prevalence], dtype=torch.float64)
    hit = good.all(1)
    eliminated = bad.any(1)
    confirmed = hit[:, 0:1] & hit[:, 1:]
    failed = (eliminated[:, 0:1] | eliminated[:, 1:]) & positive
    valid = panels.isfinite().all((1, 3))
    return confirmed, failed & valid[:, 1:] & valid[:, :1]


def breadth(confirmed):
    any_hit = confirmed.any(-1)
    return bool(any_hit[0] & any_hit[[1, 2, 4, 5]].any() & any_hit[[3, 6]].any())


def yield_range(hits, unknown, interval):
    if interval is None:
        return None
    cost = ten(interval, dtype=torch.float64)
    finite(cost)
    require(
        cost.shape == (2,) and bool((cost[1] >= cost[0]) & (cost[0] > 0)), "denominator"
    )
    return (torch.stack([hits, hits + unknown]).double() / cost.flip(0)).tolist()


def resources(row):
    if row is None:
        return None
    if not (
        row.get("independently_verified")
        and row.get("matched_policy")
        and row.get("simultaneous_coverage") == 0.975
        and row.get("block_receipt")
    ):
        return None
    access = ten(
        [row[k] for k in ("weights", "state", "data", "replay", "coverage")],
        dtype=torch.float64,
    )
    costs = ten(
        [row[k] for k in ("lifecycle_usd", "physical_tb", "date_usd")],
        dtype=torch.float64,
    )
    finite(access, costs)
    require(
        bool(
            ((access >= 0) & (access <= 1)).all()
            and (costs[:, 0] > 0).all()
            and (costs[:, 1] >= costs[:, 0]).all()
        ),
        "resources",
    )
    return access, costs


def compare(delta, win, lose, excluded, ours, theirs):
    """delta already carries the joint science allocation, candidate minus incumbent."""
    if delta.shape != (7, 2, 3, 3) or not bool(torch.isfinite(delta).all()):
        return "unresolved"
    same = bool((win | ~lose).all())
    lb = delta[..., 1]
    ub = delta[..., 2]
    if bool((ub < 0).any() and (lb > 0).any()):
        return "tradeoff"
    a = resources(ours)
    b = resources(theirs)
    if a is None or b is None:
        return "unresolved"
    access, cost = a
    other, expense = b
    if not (same and breadth(win) and bool((access >= other).all() and access[3] == 1)):
        return "unresolved"
    if not bool((cost[:, 1] <= expense[:, 0]).all()):
        return "unresolved"
    strict = (
        (lb > 0).any()
        | (access > other).any()
        | (cost[:, 1] < expense[:, 0]).any()
        | (win & ~lose).any()
    )
    if bool((lb >= 0).all() & strict):
        return "strict"
    if bool(
        (lb >= ten([-0.05, -0.025, -0.025], dtype=torch.float64)).all()
        & (
            (cost[:, 1] <= 0.9 * expense[:, 0]).any()
            | (win.any(1) & excluded.all(1)).any()
        )
    ):
        return "practical"
    return "unresolved"


def point_frontier(points):
    # All axes maximize. Cost signs have already been reversed.
    if not points:
        return []
    z = torch.stack(list(points.values()))
    finite(z)
    dom = (z[:, None] >= z[None]).all(2) & (z[:, None] > z[None]).any(2)
    return [key for key, flag in zip(points, dom.any(0).tolist()) if not flag]


def summary(panel, allowed, cost, proxy):
    hit, fail = classify(panel, allowed)
    count = hit.any(1).sum()
    unknown = (~hit.any(1) & ~fail.all(1)).sum()
    cost = cost or {}
    out = dict(
        routes=hit.tolist(),
        ruled_out_under_search=fail.tolist(),
        confirmed=int(count),
        unresolved=int(unknown),
        breadth=breadth(hit),
        tasks_per_service_usd=yield_range(count, unknown, cost.get("endpoint_usd")),
        conditional_tasks_per_recipe_proxy_tb=yield_range(
            count, unknown, [proxy, proxy]
        ),
        transitions_per_lifecycle_usd=None,
        transitions_per_physical_tb=None,
    )
    if resources(cost) is not None and cost.get("verified_transitions") is not None:
        y, r = ten(cost["verified_transitions"])
        require(bool((y >= 0) & (r >= 0)), "transition counts")
        out.update(
            transitions_per_lifecycle_usd=yield_range(y, r, cost["lifecycle_usd"]),
            transitions_per_physical_tb=yield_range(y, r, cost["physical_tb"]),
        )
    return out
