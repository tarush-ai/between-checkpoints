"""Symmetric two-factor credit. Time first, optional site axes, coordinates last."""
from .lineage import require

CUTS = (.005, .01, .02, .05)


def finite(*xs):
    import torch as t
    require(xs and all(x.is_cuda and x.device == xs[0].device and x.dtype == t.float64 and
                       x.isfinite().all() for x in xs), "finite CUDA binary64")


def dot(a, b):
    require(a.shape == b.shape, "coordinate axes")
    return (a*b).sum(-1)


def classify(d, j, ed, ej, floor=.02):
    """0 means unresolved. Signed compares A vs B. Absolute requires a strong net too."""
    finite(d, j, ed, ej)
    require(d.shape == j.shape == ed.shape == ej.shape and (ed >= 0).all()
            and (ej >= 0).all() and floor >= 0, "error shape")
    from .bounds import up
    sd = d.sign()*(d.abs() > up(floor+ed))
    sj = j.sign()*(j.abs() > up(floor+ej))
    return dict(A=(d+j)/2, B=(d-j)/2, D=d, J=j, error_D=ed, error_J=ej,
                signed=sj, absolute=sd*sj, net=sd, gap=d.sign()*j.sign()*d.abs().minimum(j.abs()))


def path(u, h, weights=None, floor=.02):
    """Compute direct and chained at every prefix. Mix *contributions* before classifying."""
    import torch as t
    finite(u, h)
    require(u.shape == h.shape and u.ndim >= 2 and len(u) >= 2, "path")
    def mix(x):
        if weights is None:
            return x
        finite(weights)
        require(x.ndim == 2 and weights.shape == x.shape[1:] and (weights >= 0).all()
                and (weights.sum()-1).abs() < 1e-12, "mixture")
        return (x*weights).sum(-1)
    m = mix(dot(u,h))
    d = m[1:]-m[0]
    def alloc(x, y, v, w, chain):
        a, b = mix(dot((x+y)*.5, w-v)), mix(dot((v+w)*.5, y-x))
        if chain:
            a, b = a.cumsum(0), b.cumsum(0)
        require((a+b-d).abs().amax() < 1e-7, "closure")
        result = classify(d, a-b, t.zeros_like(d), t.zeros_like(d), floor)
        result.update(A=a, B=b, closure=a+b-d)
        return result
    direct = alloc(u[:1].expand_as(u[1:]), u[1:], h[:1].expand_as(h[1:]), h[1:], False)
    dense = alloc(u[:-1], u[1:], h[:-1], h[1:], True)
    return dict(direct=direct, chain=dense, displacement=dense["A"]-direct["A"],
                flip=direct["absolute"]*dense["absolute"] < 0,
                signed_flip=direct["signed"]*dense["signed"] < 0,
                prefixes=len(d), margin=m)


def chronological(dates, step):
    require(type(step) is int and step > 0 and len(dates) >= 2
            and all(type(k) is int and k >= 0 for k in dates)
            and all(b-a == step for a,b in zip(dates, dates[1:])), "lost edge")


def conventions(u, h, gain, dates, step, order, weights=None):
    import torch as t
    chronological(dates, step)
    finite(u, h, gain)
    require(len(dates) == len(u) and gain.shape == (len(u), u.shape[-1]) and
            (gain != 0).all() and sorted(order) == list(range(len(u)-1)), "gain/order")
    g = gain.reshape((len(u),)+(1,)*(u.ndim-2)+(u.shape[-1],))
    def joint(x):
        return t.cat([x[:1], x[:1]+x.diff(dim=0)[order].cumsum(0)])
    native = path(u,h,weights)
    alt = path(u*g,h/g,weights)
    perm = path(joint(u),joint(h),weights)
    for other in (alt, perm):
        require(t.allclose(native["chain"]["D"][-1], other["chain"]["D"][-1],
                           atol=1e-7, rtol=0), "endpoint drift")
    return dict(native=native, reader_gain=alt, reordered_control=perm,
                sweep={str(c): path(u,h,weights,c)["flip"][-1] for c in CUTS},
                dates=dates, class_name="point_estimate")


def excursions(x, tolerance=0.):
    """Keep zeros and uncertain runs, including paths with even crossing parity."""
    import torch as t
    finite(x)
    require(len(x) >= 2 and tolerance >= 0, "scalar")
    signs = x.sign()*(x.abs() > tolerance)
    previous = t.zeros_like(signs[0])
    events = []
    for s in signs:
        events.append(previous*s < 0)
        previous = t.where(s != 0, s, previous)
    crossings = t.stack(events)
    below = x < t.minimum(x[0],x[-1])-tolerance
    above = x > t.maximum(x[0],x[-1])+tolerance
    increments = x.diff(dim=0)
    return dict(crossings=crossings, unresolved=signs == 0, count=crossings.sum(0),
                parity=crossings.sum(0)%2, below=below, above=above,
                same_sign_return=(signs[0]*signs[-1] > 0) & crossings.any(0),
                adjacent_cancel=((increments[:-1]+increments[1:]).abs() <= tolerance)
                & (increments[:-1].abs() > tolerance))


def writer(a, d, floor, polar=False, fraction=.1):
    finite(a, d, floor)
    require(a.shape == d.shape[:-1] and floor.shape == a.shape[1:] and
            len(a) >= 2 and (floor >= 0).all() and fraction > 0, "writer")
    if polar:
        r = d.norm(dim=-1)
        require((r > 0).all(), "zero polar radius")
        a, d = a*r, d/r[...,None]
    net = a[-1,...,None]*d[-1]-a[0,...,None]*d[0]
    n2 = dot(net,net)
    def alloc(x, y):
        p = ((x.diff(dim=0)[...,None])*(y[:-1]+y[1:])*.5).sum(0)
        v = ((x[:-1]+x[1:])[...,None]*y.diff(dim=0)*.5).sum(0)
        require(((p+v-net).abs() < 1e-7).all(), "write closure")
        j = dot(p,p)-dot(v,v)
        win = j.sign()*(n2 > floor.square())*(j.abs() > fraction*n2)
        return dict(P=p, V=v, J=j, winner=win)
    direct, chain = alloc(a[[0,-1]],d[[0,-1]]), alloc(a,d)
    return dict(direct=direct, chain=chain, net2=n2, polar=polar,
                flip=direct["winner"]*chain["winner"] < 0, scalar=excursions(a))


def check_channel(u, h, scores, margins, errors, production_error, dates, edges,
                  identity, eligible, recorded, direct_scores=None, direct_errors=None, floor=.02):
    """Independent reference for 06. scores order 00,01,10,11. Validation worker only."""
    import torch as t
    chronological(dates, 1)
    finite(u,h,scores,margins,errors,production_error)
    require(u.shape == h.shape and len(u) == len(dates) and margins.shape == u.shape[:-1]
            and scores.shape == (*margins[1:].shape,4) and errors.shape == scores.shape
            and production_error.shape == margins.shape and (errors >= 0).all()
            and (production_error >= 0).all(), "channel shape")
    require(len(edges) == len(dates)-1 and len(identity) == len(dates) and
            eligible.shape == margins[1:].shape and eligible.dtype == t.bool and eligible.all()
            and recorded.shape == scores.shape, "edge count")
    finite(recorded)
    for i, edge in enumerate(edges):
        require(edge["from"] == [dates[i], identity[i]] and
                edge["to"] == [dates[i+1], identity[i+1]] and edge["carry_verified"] is True
                and edge["contrast"] == edges[0]["contrast"] and edge["contrast"], "carry")
    def independent(x,y):
        return t.stack([(x[i]*y[j]).sum(-1) for i,j in ((0,0),(0,1),(1,0),(1,1))],-1)
    truth = independent((u[:-1],u[1:]), (h[:-1],h[1:]))
    require(((scores-truth).abs() <= errors).all(), "cross-score parity")
    deviation = margins-dot(u,h)
    require((deviation.abs() <= production_error).all(), "production score")
    require(((scores[:-1,...,3]-scores[1:,...,0]).abs() <=
             errors[:-1,...,3]+errors[1:,...,0]).all(), "nonmatching carry")
    d = scores[-1,...,3]-scores[0,...,0]
    ed = errors[-1,...,3]+errors[0,...,0]
    j = scores[...,1]-scores[...,2]
    ej = errors[...,1]+errors[...,2]
    delta = scores[...,3]-scores[...,0]
    expected = t.stack(((delta+j)*.5,(delta-j)*.5,delta,j),-1)
    rounding = 16*t.finfo(t.float64).eps*scores.abs().sum(-1)
    require(((recorded-expected).abs() <= rounding[...,None]).all(), "recorded allocation")
    # Compare with independent direct contractions, preserving production precision separately.
    reference = path(u,h,floor=floor)
    production = from_j(margins,j,production_error,ej,dates,floor)["chain"]
    chain = classify(d,j.sum(0),ed,ej.sum(0),floor)
    direct = None
    if direct_scores is not None:
        finite(direct_scores,direct_errors)
        require(direct_scores.shape == direct_errors.shape == scores[0].shape and
                ((direct_scores-independent(u[[0,-1]],h[[0,-1]])).abs() <= direct_errors).all(),
                "sparse endpoints")
        direct = classify(direct_scores[...,3]-direct_scores[...,0],
                          direct_scores[...,1]-direct_scores[...,2],
                          direct_errors[...,3]+direct_errors[...,0],
                          direct_errors[...,1]+direct_errors[...,2],floor)
    return dict(chain=chain,direct=direct,adjacent_J=j,deviation=deviation,
                production=production,reference_chain=reference["chain"],
                sparse_supported=direct is not None, exposure="sealed-truth")


def nested(u,h,dates,step,strides,weights=None,floor=.02):
    """Same endpoints for every nested thinning. Undefined parity survives a tied level."""
    import torch as t
    chronological(dates,step)
    require(len(u) == len(dates) and strides and strides[-1] == step and
            all(type(s) is int and s > 0 and s % step == 0 and
                (dates[-1]-dates[0]) % s == 0 for s in strides)
            and all(x > y and x % y == 0 for x,y in zip(strides,strides[1:])), "nested grid")
    answers = []
    for stride in strides:
        thin = stride//step
        a = path(u[::thin],h[::thin],weights,floor)
        answers.append({k:v[-1] for k,v in a["chain"].items()})
    def parity(key):
        signs = t.stack([a[key] for a in answers])
        supported = (signs != 0).all(0)
        switches = signs[1:]*signs[:-1] < 0
        odd = switches.sum(0)%2
        require((~supported | (odd == (signs[0]*signs[-1] < 0))).all(),"parity")
        return dict(winners=signs,swaps=switches,parity=odd.masked_fill(~supported,-1),
                    supported=supported)
    return dict(strides=strides,allocations=answers,signed=parity("signed"),
                absolute=parity("absolute"),net=excursions(dot(u,h)))


def from_j(margins,j,margin_error,j_error,dates,floor=.02):
    """A sealed adjacent scalar series does not identify sparse cross-scores."""
    chronological(dates,1)
    finite(margins,j,margin_error,j_error)
    require(len(dates) == len(margins) and margins.shape == margin_error.shape and
            j.shape == j_error.shape and
            j.shape == margins[1:].shape and (margin_error >= 0).all() and
            (j_error >= 0).all(), "J series")
    from .bounds import around, up
    totals = around(margins,margin_error)
    difference = (totals[-1]-totals[0]).checked()
    accumulated = around(j,j_error).sum().checked()
    d = margins[-1]-margins[0]
    total_j = j.sum(0)
    def allowance(center,box):
        return up((center-box.lo).abs().maximum((box.hi-center).abs()))
    return dict(direct=None,sparse_supported=False,
                chain=classify(d,total_j,allowance(d,difference),allowance(total_j,accumulated),floor),
                exposure="sealed-truth")
