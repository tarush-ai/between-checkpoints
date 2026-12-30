"""Historical natural edit panels, all five arms. Probability and nat scales stay separate."""
from .credit import finite
from .lineage import require
from .views import ARMS


def metrics(v):
    increments = v.diff(dim=0).abs()
    departure = (v-v[0]).abs()
    return dict(level=v.mean(0), baseline=v[0], path=increments.sum(0),
                per_transition=increments.mean(0), median_increment=increments.median(0).values,
                range=v.amax(0)-v.amin(0), peak=departure.amax(0), when=departure.argmax(0),
                final=departure[-1], transitions=len(increments))


def window(clean, edited, start, noise, scale_floor, relative, target_floor, tolerance):
    """Preserve every site, including subthreshold controls, on one complete dense grid."""
    import torch as t
    finite(clean,edited,noise,scale_floor,target_floor)
    require(clean.shape == (21,64) and edited.shape == (21,5,64,2)
            and all(x.shape == (5,1) and (x > 0).all() for x in (noise,scale_floor,target_floor))
            and relative > 0 and tolerance >= 0 and start % 20 == 0, "window axes")
    logp, tv = edited.unbind(-1)
    require((clean <= tolerance).all() and (logp <= tolerance).all() and
            ((tv >= 0) & (tv <= 1+tolerance)).all(), "probability")
    s = clean.exp()[:,None]-logp.exp()
    plus = tv-s.clamp_min(0)
    minus = tv-(-s).clamp_min(0)
    excess = tv-s.abs()
    require((excess >= -tolerance).all(), "negative excess")
    utility = clean[:,None]-logp
    maximum = metrics(excess)
    target = metrics(s)
    scale = excess[0].abs().maximum(scale_floor)
    hit = maximum["peak"] > .001
    return dict(start=start,phase=start*3//29053,arms=ARMS,n_sites=64,windows=1,
                clean_probability=clean[0].exp(),target=target,excess=maximum,
                scaled=metrics(excess/scale),nat=metrics(utility),tv=metrics(tv),
                outside=metrics(tv-.5*s.abs()),series=excess,
                edit_bound=.5*sum(x.diff(dim=0).abs() for x in (s,plus,minus)),
                excursions=hit,miss=hit & (maximum["final"] <= .001),
                tiny_target=hit & (target["peak"] < .00001),
                arm_quiet=target["peak"] < target_floor,rounding_flags=excess < 0,
                floors=t.stack([t.full_like(scale,.001),relative*scale,noise.expand_as(scale)]))


def thin(series, floors, strides=(1,2,4,5,10,20)):
    """[window,time,arm,site]. Same endpoints and threshold per window at every offset."""
    finite(series,floors)
    require(series.ndim == 4 and series.shape[1:] == (21,5,64) and
            floors.shape == (len(series),3,5,64) and (floors > 0).all(), "offset axes")
    result = []
    for stride in strides:
        require(type(stride) is int and 1 <= stride <= 20, "stride")
        for offset in range(stride):
            idx = sorted({0,20,*range(offset,21,stride)})
            sampled = series[:,idx]
            dep = (sampled-sampled[:,:1]).abs()
            variation = sampled.diff(dim=1).abs().sum(1)
            result.append(dict(stride=stride,offset=offset,visits=idx,
                               hits=dep.amax(1)[:,None] > floors,
                               departure_rate=(dep[:,1:,None] > floors[:,None]).double().mean(1),
                               path=variation,per_update=variation/20,n=len(series),sites=64))
    return result


def phase_contrast(level, variation, probability, phase, bins):
    """Exact site and initial clean probability bin. Equal counts in each third per cell."""
    import torch as t
    finite(level,variation,probability,bins)
    require(level.shape == variation.shape == (len(phase),5,64) and
            probability.shape == (len(phase),64) and phase.is_cuda and phase.ndim == 1 and
            ((phase >= 0) & (phase < 3)).all() and bins.ndim == 1 and (bins.diff() > 0).all(),
            "phase axes")
    groups = t.bucketize(probability,bins)
    kept = t.zeros_like(groups,dtype=t.bool)
    for b in range(len(bins)+1):
        mask = (groups == b)[None] & (phase[None,:,None] ==
                                      t.arange(3,device=level.device)[:,None,None])
        common = mask.sum(1).amin(0)
        kept |= (mask & (mask.long().cumsum(1) <= common)).any(0)
    means, counts = [], []
    for i in range(3):
        sel = kept & (phase[:,None] == i)
        n = sel.sum(0)
        counts.append(n)
        means.append(t.stack([(x*sel[:,None]).sum(0)/n.masked_fill(n == 0,1)
                              for x in (level,variation)]))
    values = t.stack(means).masked_fill((counts[0] == 0)[None,None,None,:],t.nan)
    change = values[-1]-values[0]
    return dict(phase=values,counts=t.stack(counts),included=kept,before=len(phase),
                late_minus_early=change,interaction=change-change[:,4:5])


def stationary_control(series, calibration, seed):
    """Resample whole centered calibration windows jointly across sites and arms."""
    import torch as t
    finite(series,calibration)
    require(series.shape[1:] == calibration.shape[1:] and len(calibration), "calibration")
    rng = t.Generator(device=series.device).manual_seed(seed)
    draw = t.randint(len(calibration),(len(series),),generator=rng,device=series.device)
    residual = calibration-calibration.mean(1,keepdim=True)
    return dict(simulated=True,draw=draw,series=series.mean(1,keepdim=True)+residual[draw])


def pilot(starts, series, target_peak, discovery_sites, held_sites, seed, cost):
    """Sample windows, never held values. Early tie break on discovery displacement."""
    import torch as t
    finite(series,target_peak)
    require(starts.is_cuda and starts.ndim == 1 and len(starts.unique()) == len(starts)
            and series.shape == (len(starts),21,len(discovery_sites)) and
            target_peak.shape == (len(starts),len(discovery_sites)) and
            discovery_sites and held_sites and set(discovery_sites).isdisjoint(held_sites)
            and len(set(discovery_sites)) == len(discovery_sites), "pilot split")
    rng = t.Generator(device=series.device).manual_seed(seed)
    dx = (series-series[:,:1]).abs().amax(2)
    visible = dx.amax(1) > .001
    shift = target_peak.amax(1) >= .00001
    plan = []
    for name, mask in (("uniform",t.ones_like(shift)),("excess_only",visible & ~shift),
                       ("target",shift),("quiet",~visible & ~shift)):
        pool = t.where(mask)[0]
        chosen = pool[t.randperm(len(pool),device=series.device,generator=rng)[:4]]
        w = starts[chosen]
        plan.append(dict(stratum=name,start=w,peak=w+dx[chosen].argmax(1),end=w+20,
                         random=w+t.randint(1,20,w.shape,device=w.device,generator=rng),
                         denominator=len(pool),probability=[len(w),len(pool)] if len(pool) else None,
                         shortage=4-len(w)))
    require(all(cost[k] >= 0 for k in ("replay_seconds","bytes_per_visit","eval_seconds")),
            "pilot price")
    visits = sum((4-row["shortage"])*4 for row in plan)
    return dict(draws=plan,seed=seed,visits_before_reuse=visits,held=held_sites,
                seconds=cost["replay_seconds"]+visits*cost["eval_seconds"],
                bytes=visits*cost["bytes_per_visit"],scope="selection only")
