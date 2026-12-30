"""A construction estimator, a separate dual bound, and empirical clock falsifiers."""
from .bounds import Box, exact, around, up
from .credit import finite
from .lineage import require, digest, pin

BUDGETS = (0,1,2,4,8,16,32,64)


def probe_order(probes, construction_q, family, held, seed, mode="leverage"):
    """Greedy residual energy on a construction contrast matrix. No held score input."""
    import torch as t
    finite(probes,construction_q)
    require(probes.ndim == construction_q.ndim == 2 and
            probes.size(1) == construction_q.size(1) and len(probes) >= 64 and
            len(family) == len(construction_q) > 0 and held and
            (mode == "oracle" or held not in family), "family leak")
    gen = t.Generator(device=probes.device).manual_seed(seed)
    if mode == "random":
        return t.randperm(len(probes),generator=gen,device=probes.device)[:64]
    if mode == "redundant":
        return t.zeros(64,dtype=t.long,device=probes.device)
    require(mode in ("leverage","oracle"), "ranking")
    z = probes.clone()
    chosen = t.zeros(len(z),device=z.device,dtype=t.bool)
    order = []
    for _ in range(64):
        unit = z/z.norm(dim=1,keepdim=True).clamp_min(1e-12)
        score = (unit@construction_q.T).square().mean(1)
        i = score.masked_fill(chosen,-t.inf).argmax()
        chosen[i] = True
        order.append(i)
        v = unit[i]
        z = z-(z@v)[:,None]*v
    return t.stack(order)


def fit(H, q):
    import torch as t
    finite(H,q)
    require(H.ndim == 2 and q.shape == H.shape[1:], "span axes")
    if not len(H):
        return q.new_empty((0,))
    return t.linalg.pinv(H.T,rtol=1e-10)@q


def residual(H, q, y, centers, radius, err_H, err_q, err_y, err_centers, c):
    """Conditional on componentwise H, q, y, center boxes and upper displacement radii.
    Any finite coefficients are valid. Never infer radius from the endpoint chord.
    """
    finite(H,q,y,centers,radius,c)
    require(H.ndim == 2 and q.shape == H.shape[1:] and y.shape == c.shape == H.shape[:1]
            and centers.shape == (2,len(q)) and radius.shape == (2,) and (radius >= 0).all(),
            "bound shape")
    Q,Y,M,Z = around(q,err_q),around(y,err_y),around(H,err_H),around(centers,err_centers)
    residual = Q-(M*exact(c[:,None])).sum() if len(c) else Q
    fitted = (Y*exact(c)).sum() if len(c) else exact(q.new_zeros(()))
    size = up(residual.sq().sum().hi.sqrt())
    center = fitted+(Z*residual).sum(1)
    spread = up(size*radius)
    outer = center+Box(-spread,spread)
    result = outer[0].meet(outer[1])
    return dict(interval=result.values(), residual_upper=size, fitted=fitted.values(),
                anchor_intervals=outer.values(), scope="conditional on input bounds")


def reader_chain(h, err_h, endpoints, err_endpoints, middle, floor=.02):
    """One oriented margin. Interior dictionaries contain same-reader scores only."""
    finite(h,endpoints)
    require(h.ndim == 2 and endpoints.shape == (2,h.shape[1]) and len(middle) == len(h)-2
            and len(middle) > 0 and floor >= 0, "reader path")
    H,U = around(h,err_h),around(endpoints,err_endpoints)
    d = (H[-1]*U[1]).sum()-(H[0]*U[0]).sum()
    direct = (H[-1]*U[0]).sum()-(H[0]*U[1]).sum()
    chain = (H[1]*U[0]).sum()-(H[-2]*U[1]).sum()
    pieces = []
    for i,row in enumerate(middle,1):
        q = h[i+1]-h[i-1]
        Q = H[i+1]-H[i-1]
        error = up((q-Q.lo).abs().maximum((q-Q.hi).abs()))
        term = residual(q=q,err_q=error,centers=endpoints,err_centers=err_endpoints,
                        c=fit(row["H"],q),**row)
        chain = chain+Box(*term["interval"])
        pieces.append(term)
    def sign(b):
        b.checked()
        return (b.lo > floor).long()-(b.hi < -floor).long()
    return dict(D=d.values(),direct=direct.values(),chain=chain.values(),terms=pieces,
                signed=sign(chain),absolute=sign(chain)*sign(d),
                flip=sign(d).ne(0) & (sign(chain)*sign(direct) < 0))


def compare(base, probes, order, mode, q, err_q, centers, err_centers,
            radius, row_radius, exact_pair, costs, cap):
    """One calibrated target. Operator charges full payloads, including shared features.
    Each probe carries its measurement, vector and uncertainties in native storage units.
    """
    import torch as t
    finite(q,centers,radius,row_radius)
    require(mode in ("leverage","oracle","random","redundant") and order.shape == (64,)
            and order.is_cuda and order.dtype == t.long and (order >= 0).all()
            and (order < len(probes["H"])).all(), "probe order")
    require(row_radius.shape == (2,2) and (row_radius >= 0).all(), "per-row motion")
    out = []
    def add(name, measured, data, rad):
        require(type(measured) is int and measured > 0 and measured <= cap, "byte budget")
        coeff = fit(data["H"],q)
        r = q-data["H"].T@coeff
        estimate = coeff@data["y"]+r@centers.mean(0)
        bounds = residual(**data,q=q,err_q=err_q,centers=centers,err_centers=err_centers,
                          radius=rad,c=coeff)
        out.append(dict(arm=name,bytes=measured,unused=cap-measured,cap=cap,
                        estimate=estimate,bounds=bounds))
    require(set(base) == set(probes) == {"H","y","err_H","err_y"}, "probe fields")
    for n in BUDGETS:
        data = {k:t.cat([x,probes[k][order[:n]]]) for k,x in base.items()}
        add(f"{mode}-{n}", costs["base"]+sum(costs["increments"][:n]),data,radius)
    require(len(costs["increments"]) == 64 and all(type(b) is int and b > 0
            for b in costs["increments"]), "probe charges")
    add("row-motion",costs["motion"],base,radius.minimum(up(row_radius[:,0]+row_radius[:,1])))
    if exact_pair is not None:
        # A designated retained pair on a separate benchmark cohort, never revealed to predictor.
        finite(exact_pair)
        require(exact_pair.shape == centers.shape and
                exact_pair.numel()*exact_pair.element_size() <= costs["exact"] <= cap, "literal cost")
        target = ((exact(exact_pair[0])-exact(exact_pair[1]))*around(q,err_q)).sum()
        out.append(dict(arm="literal",bytes=costs["exact"],cap=cap,unused=cap-costs["exact"],
                        bounds=target.values()))
    return dict(arms=out,oracle=mode == "oracle",equal_bytes=len({x["bytes"] for x in out}) == 1)


def frontier(rows):
    """Pareto comparisons use actual byte totals, never ceil to the nearest available arm."""
    groups = {}
    for r in rows:
        require(r["n"] > 0 and r["bytes"] > 0 and 0 <= r["calls"] <= r["n"], "denominator")
        key = (r["cohort"],r["n"],r["bytes"],r["error_budget"])
        groups.setdefault(key,[]).append(r)
    return [dict(key=k,arms=v,matched=len({x["arm"] for x in v if not x["oracle"]}) > 1,
                 valid=all(x["failed_coverage"] == 0 for x in v),
                 coverage_counts=[[x["calls"],x["n"]] for x in v]) for k,v in groups.items()]


def dictionary(rows, valid_ids, tokenizer, bank, model, controls):
    """Ordered pairs from 05. No guesses, silent truncation or padding with duplicate IDs."""
    rank = {k:i for i,k in enumerate(("legacy","dense","grammar","control"))}
    require(tokenizer == model["tokenizer_sha"] and len(set(valid_ids)) == len(valid_ids)
            and all(type(i) is int and 0 <= i < model["vocab_size"] for i in valid_ids),
            "token mask")
    valid = set(valid_ids)
    chosen, coverage, missing = {}, [], []
    require([rank[x["group"]] for x in rows] == sorted(rank[x["group"]] for x in rows)
            and len(set(controls)) == len(controls) and all(type(i) is int for i in controls),
            "dictionary order")
    for row in rows:
        pair = row["pair"]
        require(len(pair) >= 2 and len(set(pair)) == len(pair) and row["family"] is not None
                and row["site"] is not None and all(type(i) is int for i in pair), "answer pair")
        for token in pair:
            if token in valid and token not in chosen and len(chosen) < 160:
                chosen[token] = len(chosen)
        slots = [chosen.get(i) for i in pair]
        result = dict(family=row["family"],group=row["group"],site=row["site"],
                      pair=pair,slots=slots)
        coverage.append(result)
        if None in slots:
            missing.append(result)
    for token in controls:
        if token in valid and token not in chosen and len(chosen) < 160:
            chosen[token] = len(chosen)
    plan = dict(tokenizer=pin(tokenizer),bank=pin(bank),rows=list(chosen),coverage=coverage,
                plus=list(chosen)[:64],expansion=list(chosen)[64:],
                frozen_sha=digest([model,list(chosen)]),
                missing=missing,shortage=160-len(chosen),orientation="first-minus-second",
                gain="in H",bias="absent",frozen=len(chosen) == 160 and not missing)
    return dict(plan,sha256=digest(plan))


def clocks(p, end, observed, err, partition=None):
    """Point endpoints and empirical score slack. Rows have ONE common clock per date."""
    import torch as t
    finite(p,end,observed,err)
    require(p.ndim == 2 and p.shape == end.shape == observed.shape == err.shape and
            min(p.shape) > 0 and (err >= 0).all(), "clock rows")
    slope = end-p
    flat = slope == 0
    scale = t.where(flat,1.,slope)
    a,b = (observed-p-err)/scale,(observed-p+err)/scale
    good = (observed-p).abs() <= err
    low = t.where(flat,t.where(good,-t.inf,t.inf),a.minimum(b))
    high = t.where(flat,t.where(good,t.inf,-t.inf),a.maximum(b))
    l,i = low.max(1)
    u,j = high.min(1)
    left,right = l.clamp_min(0),u.clamp_max(1)
    single = (low.clamp_min(0) > high.clamp_max(1))
    out = dict(interval=(left,right),single=single,conflict=(left > right) & ~single.any(1),
               witness=t.stack((i,j),1),affine=l <= u,segment=left <= right,
               monotone=left.cummax(0).values <= right,precision="empirical")
    if partition is not None:
        # endpoint log partitions and both directional derivatives for each hidden H
        z0,z1,g0,g1,z,eps = partition
        finite(*partition)
        require(all(x.shape == p.shape for x in partition) and (eps >= 0).all(), "partition")
        # Chord and both supporting lines must be compatible at the SAME lambda.
        slopes = t.cat([z1-z0,-g0,-g1],1)
        targets = t.cat([z-eps-z0,z0-z-eps,z1-g1-z-eps],1)
        roots = targets/t.where(slopes == 0,1.,slopes)
        lo = t.where(slopes > 0,roots,-t.inf).amax(1)
        hi = t.where(slopes < 0,roots,t.inf).amin(1)
        bad = ((slopes == 0) & (targets > 0)).any(1)
        out["partition_reject"] = (left <= right) & (bad | (lo.maximum(left) > hi.minimum(right)))
    return out


def evaluate_boxes(lower, upper, truth, total, total_error, floor=.02):
    """Independent post-seal audit of J. Failed inclusion precedes all precision claims."""
    finite(lower,upper,truth,total,total_error)
    require(lower.shape == upper.shape == truth.shape == total.shape == total_error.shape
            and lower.numel() and (lower <= upper).all() and (total_error >= 0).all(), "J boxes")
    fail = (truth < lower) | (truth > upper)
    if fail.any():
        return dict(valid=False,n=truth.numel(),failed=fail,precision=None)
    strong = total.abs() > total_error+floor
    called = ((lower > floor).long()-(upper < -floor).long())*strong*total.sign()
    actual = truth.sign()*total.sign()*(truth.abs() > floor)*strong
    keep = called != 0
    return dict(valid=True,n=truth.numel(),calls=keep.sum(),abstain=(~keep).sum(),
                coverage=keep.double().mean(),truth_resolved=(actual != 0).sum(),
                precision=(called[keep] == actual[keep]).double().mean() if keep.any() else None)


def retained_bytes(width, count, layout, packets, common):
    """Use the actual sealed tensor extents. Shared arenas must be charged once per design."""
    require(width > 0 and type(common) is int and common >= 0 and count in BUDGETS,
            "probe budget")
    seen = set()
    extent = common
    for row in packets:
        require(pin(row["object"]) not in seen and all(type(row[k]) is int and row[k] >= 0
                for k in ("bytes","metadata","padding")), "packet ledger")
        seen.add(row["object"])
        extent += row["bytes"]+row["metadata"]+row["padding"]
    require(layout in ("probes","legacy","motion","literal","J","cross"), "layout")
    if layout == "literal":
        require(sum(x["bytes"] for x in packets) >= 4*width*count, "row size")
    if layout == "probes":
        require(sum(x["bytes"] for x in packets) >= 4*count, "score size")
    return extent


def allocation_curve(steps, base, probes, indices, radius, row_motion, arm, prices):
    """Held predictions only. steps supplies admissible endpoints, H, errors, and floor.
    All n use the same base and same sealed construction ranking. No J or literal interior.
    """
    import torch as t
    require(arm in ("leverage","random","redundant") and indices.shape == (64,)
            and indices.dtype == t.long and indices.is_cuda and (indices >= 0).all()
            and len(base) == len(probes) == len(radius) == len(row_motion) == len(steps["h"])-2,
            "budget inputs")
    rows = []
    for n in (*BUDGETS,"motion"):
        middle = []
        for b,p,r,delta in zip(base,probes,radius,row_motion):
            require(set(b) == set(p) == {"H","y","err_H","err_y"} and
                    (indices < len(p["H"])).all() and delta.shape == (2,2) and
                    (delta >= 0).all(), "probe fields")
            finite(r,delta)
            m = 0 if n == "motion" else n
            rad = r.minimum(up(delta[:,0]+delta[:,1])) if n == "motion" else r
            middle.append(dict({k:t.cat([x,p[k][indices[:m]]]) for k,x in b.items()},radius=rad))
        key = str(n)
        require(type(prices[key]) is int and prices[key] > 0, "recorded price")
        rows.append(dict(n=n,bytes=prices[key],prediction=reader_chain(**steps,middle=middle)))
    return dict(arm=arm,rows=rows)


def grouped_clocks(p, end, observed, err, pairs, group):
    """Single date or stack of dates. Raw-option clocks share the same logit constraints."""
    finite(p,end,observed,err)
    require(p.ndim == 3 and p.shape[1:] == (len(pairs),2) and
            p.shape == end.shape == observed.shape == err.shape and
            all(len(q) == 2 and q[0] != q[1] for q in pairs), "option rows")
    require(group in ("pair","token","matrix"), "clock null")
    buckets = {}
    for i,pair in enumerate(pairs):
        for offset,token in enumerate(pair):
            key = token if group == "token" else tuple(sorted(pair)) if group == "pair" else "all"
            buckets.setdefault(key,[]).append(2*i+offset)
    results = []
    for key, ix in buckets.items():
        data = [x.flatten(1)[:,ix] for x in (p,end,observed,err)]
        unique_pairs = len({tuple(sorted(pairs[j//2])) for j in ix})
        results.append(dict(key=key,rows=ix,cross_pair=unique_pairs > 1,**clocks(*data)))
    return dict(groups=results,group=group,shared=sum(x["cross_pair"] for x in results))
