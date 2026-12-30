"""Whole normalized SwiGLU residual Jacobians, finite behavior and supplied control sets."""
from itertools import combinations

import torch as t
from torch.nn import functional as F

from .guard import require, finite, on_device
from .edits import project, matched_norm


QUARTET = (1319, 1338, 449, 565)


def subsets(group):
    require(group and len(group) == len(set(group)), "unique nonempty coalition")
    return [s for k in range(len(group)+1) for s in combinations(group, k)]


def matched_controls(group, candidates, layer, energy, opportunity, loss, influence, calipers):
    """Rows already sampled independently. Match each member without replacement."""
    finite(energy, opportunity, loss, influence, calipers)
    on_device(energy.device, group, candidates, layer)
    require(group.ndim == 1 and candidates.ndim == 2 and len(group) == candidates.shape[1]
            and group.unique().numel() == len(group), "control dimensions")
    require(calipers.shape == (4,) and (calipers > 0).all(), "positive calipers")
    features = t.stack([energy, opportunity, loss, influence], -1).double()
    require(features.ndim == 2 and layer.shape == energy.shape and (group >= 0).all()
            and (group < len(features)).all() and (candidates >= 0).all()
            and (candidates < len(features)).all(), "control roster")
    dif = (features[candidates]-features[group]).abs()/calipers
    legal = ((layer[candidates] == layer[group]).all(1) &
             ~t.isin(candidates, group).any(1) &
             (candidates.sort(1).values.diff(dim=1) > 0).all(1))
    return dict(member_distance=dif, admissible=legal & (dif <= 1).all((1, 2)),
                worst=dif.amax((1, 2)), distinct_and_same_layer=legal)


def residual_map(x, gain, read, write):
    """Return the whole output, and each unit's row derivative including RMS."""
    finite(x, gain, read, write)
    d = x.shape[-1]
    require(x.ndim == 2 and gain.shape == (d,) and write.shape[0] == d
            and read.shape == (2*write.shape[1], d), "MLP dimensions")
    r = (x.square().mean(-1, keepdim=True)+1e-6).sqrt()
    a, b = (read*gain).chunk(2, 0)
    up, gate = (x/r) @ a.T, (x/r) @ b.T
    g = gate.sigmoid()
    unit = F.silu(gate)*up
    jac = F.silu(gate)[..., None]*a + (up*g*(1+gate*(1-g)))[..., None]*b
    radial = (jac*x[:, None]).sum(-1, keepdim=True) * x[:, None] / (d*r[:, None].square())
    return x + unit @ write.T, (jac-radial)/r[:, None]


def orientation(x, gain, read, write, group, *, condition_limit, min_singular):
    """Freeze product derivatives, never silently equate this with forward deletion."""
    require(1 < condition_limit and min_singular > 0 and
            all(0 <= j < write.shape[1] for j in group), "conditioning policy")
    roster = subsets(group)
    results = {}
    for dt in (t.float32, t.float64):
        _, grad = residual_map(x.to(dt), gain.to(dt), read.to(dt), write.to(dt))
        eye = t.eye(x.shape[-1], device=x.device, dtype=dt)
        for frozen in roster:
            active = grad.clone()
            if frozen:
                active[:, list(frozen)] = 0
            j = eye + write.to(dt) @ active
            sign, logdet = t.linalg.slogdet(j)
            sv = t.linalg.svdvals(j)
            cond = sv[:, 0] / sv[:, -1]
            ok = (sv[:, -1] > min_singular) & (cond < condition_limit) & (sign != 0)
            key = ",".join(map(str, frozen)) or "intact"
            row = results.setdefault(key, {})
            row[str(dt)] = dict(sign=sign, logabsdet=logdet, minimum=sv[:, -1], condition=cond)
            row["stable"] = ok if dt == t.float32 else (
                row["stable"] & ok & (row["torch.float32"]["sign"] == sign))
    original = results["intact"]["torch.float64"]["sign"]
    flips = []
    for row in results.values():
        row["flip"] = row["stable"] & results["intact"]["stable"] & (
            row["torch.float64"]["sign"] != original)
        flips.append(row["flip"])
    stable = t.stack([r["stable"] for r in results.values()]).all(0)
    return dict(subsets=results, all_stable=stable,
                minimal_flip=stable & flips[-1] & ~t.stack(flips[:-1]).any(0))


def returns(x, y, gain, read, write, unit, origin, tolerance):
    """A ratio test can only nominate a near return, even if it rounds to zero."""
    require(origin in ("synthetic", "attained") and tolerance > 0, "return provenance")
    require(x.shape == y.shape and 0 <= unit < write.shape[1], "return alignment")
    sep = (x-y).norm(dim=-1)
    require((sep > 0).all(), "identical input")
    whole, isolated = [], []
    for z in (x, y):
        whole.append(residual_map(z, gain, read, write)[0])
        up, gate = ((z/(z.square().mean(-1, keepdim=True)+1e-6).sqrt()*gain) @ read.T).chunk(2, -1)
        isolated.append(z+(F.silu(gate)*up)[:, unit, None]*write[:, unit])
    ratio = (whole[0]-whole[1]).norm(dim=-1)/sep
    return dict(origin=origin, separation=sep, whole=ratio, near=ratio <= tolerance,
                isolated=(isolated[0]-isolated[1]).norm(dim=-1)/sep, exact_collision=None)


def components(writes, axis, noise):
    """... × member × channel. An independently chosen axis, and a norm-only control."""
    finite(writes, axis, noise)
    total = writes.sum(-2)
    parallel = project(total, axis)
    return dict(energy=writes.square().sum(-1), total=total, projected=parallel,
                perpendicular=total-parallel, norm_control=matched_norm(noise, total))


def age_cross(x0, x1, old, new, group, **policy):
    return {str(i)+str(j): orientation(x, *w, group, **policy)
            for i, x in enumerate((x0, x1)) for j, w in enumerate((old, new))}


def directional(x, v, gain, read, write, unit):
    """First and second directional derivatives of one product including RMS curvature."""
    finite(x, v, gain, read, write)
    require(x.shape == v.shape and 0 <= unit < write.shape[1], "finite direction")
    r = (x.square().mean(-1, keepdim=True)+1e-6).sqrt()
    c = (x*v).mean(-1, keepdim=True)/r.square()
    d = v.square().mean(-1, keepdim=True)/r.square()
    rays = [x/r, (v-c*x)/r, ((3*c.square()-d)*x-2*c*v)/r]
    rows = read[[unit, unit+write.shape[1]]]*gain
    (a,b), (da,db), (dda,ddb) = [(z @ rows.T).unbind(-1) for z in rays]
    s = b.sigmoid()
    first = s+b*s*(1-s)
    second = s*(1-s)*(2+b*(1-2*s))
    return dict(product=a*F.silu(b), slope=da*F.silu(b)+a*first*db,
                curvature=dda*F.silu(b)+2*da*first*db+a*(second*db.square()+first*ddb))
