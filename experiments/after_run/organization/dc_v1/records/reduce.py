"""Fan out from a single read per state. No global cache, no cross-gap lags."""
from . import views, volatility
from .credit import finite
from .lineage import pin, require, Missing

FIELDS = {"bound": {"E","A2"}, "response": {"E","A2","N"},
          "motion": {"E","A2","movement","theta","N"},
          "natural": {"natural","natural_edit"}}


def registry(consumers, available, scope):
    """Only exact same-scope lossless field projections may be reused."""
    require(consumers and len({c["id"] for c in consumers}) == len(consumers), "consumers")
    wanted = set()
    for c in consumers:
        require(c["scope"] == scope, "incompatible join")
        if c["name"] == "view":
            require(c["fields"], "empty projection")
            wanted.update(c["fields"])
        elif c["name"] in FIELDS:
            wanted.update(FIELDS[c["name"]])
        else:
            raise Missing("unknown reduction")
    all_fields = set(views.raw_fields(wanted))
    reused = {}
    for item in available:
        field = item["field"]
        if (item["scope"] == scope and item["lossless"] is True and field in all_fields
                and item["permission"] == "identical"):
            require(field not in reused, "ambiguous reuse")
            reused[field] = pin(item["receipt"])
    return dict(wanted=sorted(wanted),read=sorted(all_fields-reused.keys()),reuse=reused)


def energy(E,A2):
    """One signed E per sequence/address, including masked rows as recorded zeros."""
    import torch as t
    finite(E,A2)
    require(E.ndim == 2 and E.shape == (96,A2.shape[-1]) and A2.shape == (2,E.shape[1])
            and (A2 >= 0).all(), "row reduction")
    rows = E.reshape(2,48,-1)
    mass = rows.abs().sum(1)
    signed = rows.sum(1)
    S = A2*98304
    supported = (S > 1e-18).all(0)
    inconsistent = ((S <= 1e-18) & (mass > 1e-9)).any(0)
    def bound(n):
        return (n.square()/S.clamp_min(1e-18)).sum(0).masked_fill(~supported,t.nan)
    total = mass.sum(0)
    def cancel(x):
        return (1-x/total.clamp_min(1e-30)).masked_fill(total <= 1e-30,t.nan)
    return dict(energy=S.sum(0),half_energy=S,lower=bound(mass),signed_lower=bound(signed),
                signed=signed,mass=total,cancellation=cancel(signed.sum(0).abs()),
                within=cancel(signed.abs().sum(0)),between=cancel(signed.sum(0).abs())-
                cancel(signed.abs().sum(0)),valid=supported,inconsistent=inconsistent,
                rows=96,sites_per_half=98304)


def geometry(x,y,r,q,e):
    import torch as t
    finite(x,y,r,q,e)
    require(x.ndim == 2 and x.shape == y.shape and r.shape == q.shape == e.shape == x.shape[1:]
            and (r >= 0).all() and (q >= 0).all() and (e >= 0).all(), "motion axes")
    slack = 3e-7*(r+q+e)
    valid = ((r-q).abs() <= e+slack) & (e <= r+q+slack)
    p,z,v = x.square().sum(0),y.square().sum(0),(x*y).sum(0)
    lateral = e.square()-(q-r).square()
    fixed = (y*q-x*r).square().sum(0)
    move = fixed+v*lateral
    det = ((p*z-v.square()).clamp_min(0)*lateral.clamp_min(0)*
           ((r+q).square()-e.square()).clamp_min(0)*.25)
    supported = valid & (move > 1e-18)
    share = .5*(1-(1-4*det/move.square().clamp_min(1e-60)).clamp(0,1).sqrt())
    return dict(distance=move.clamp_min(0).sqrt().masked_fill(~valid,t.nan),
                scalar=fixed.sqrt(),signed_lateral=v*lateral,
                second=share.masked_fill(~supported,t.nan),supported=supported,
                angle=(lateral.clamp_min(0)/(r*q).clamp_min(1e-30)).sqrt().masked_fill(
                    ~valid | (r*q <= 1e-30),t.nan),bad=(move < -1e-12) | ~valid)


def scan(records, support, table, params, fetch_span, emit, device, scope, cache):
    """fetch_span yields ordered compact, combined projections. emit is reservation-local."""
    require(callable(fetch_span) and callable(emit), "services")
    spec = registry(params["consumers"],cache,scope)
    names = {c["name"] for c in params["consumers"]}
    wanted, addresses = set(spec["wanted"]), params["addresses"]
    require(addresses and len(addresses) == len(params["inclusion"]) and
            all(0 < p <= 1 for p in params["inclusion"]), "sampling")
    counts = dict(states=0,training=0,response=0,motion=0,natural=0)
    skipped = []
    for start,end in support["spans"]:
        old = pending = prior = None
        buffer = []
        def requests():
            for k in range(start,end+1):
                fields = wanted if k > start else wanted & views.POST
                required = set(views.raw_fields(fields))
                yield dict(k=k,source=records[k].observation,addresses=addresses,
                           read=sorted(required-set(spec["reuse"])),
                           reuse={n:h for n,h in spec["reuse"].items() if n in required})
        packets = iter(fetch_span(start,end,requests()))
        for k in range(start,end+1):
            packet = next(packets,None)
            require(packet is not None, "short read")
            current = views.project(packet,records[k],table,addresses,
                                    wanted if k > start else wanted & views.POST,device)
            if k == start and wanted & (views.PRE | views.MOTION):
                skipped.append([k,"missing_pre" if k else "genesis"])
            row = {}
            counts["states"] += 1
            for c in params["consumers"]:
                if c["name"] == "view":
                    keys = set(c["fields"])
                    if keys & (views.PRE | views.MOTION) and "support" in current:
                        # The token mask belongs only to a consumer that requested CE.
                        row[c["id"]] = dict(support={k:v for k,v in current["support"].items()
                                                     if k != "shifted_mask" or "CE" in keys})
                    if "arg" in keys:
                        keys.add("extrema")
                    if "scores" in keys:
                        keys.add("lexical")
                    row.setdefault(c["id"],{}).update({n:current[n] for n in keys if n in current})
            if "natural" in names:
                import torch as t
                if k % 20 == 0 and len(buffer) == 20:
                    clean,edit = zip(*(buffer+[(current["natural"],current["natural_edit"])]))
                    row["natural"] = volatility.window(t.stack(clean).double(),t.stack(edit).double(),
                                                       k-20,**params["calibration"])
                    counts["natural"] += 1
                if k % 20 == 0:
                    buffer = []
                if k % 20 == 0 or buffer:
                    buffer.append((current["natural"],current["natural_edit"]))
            if k > start and names & {"bound","response","motion"}:
                stats = energy(current["E"].double(),current["A2"].double())
                counts["training"] += 1
                if "bound" in names:
                    row["bound"] = stats
                if pending is not None:
                    x,y,r,e,history,previous,clip = pending
                    q = current["theta"][2].double()
                    row["motion"] = dict(batch=k-1,pre=k-2,post=k-1,norm_packet=k,
                        stats=history,geometry=geometry(x,y,r,q,e),prior_move=previous,clip=clip)
                    counts["motion"] += 1
                if old is not None and names & {"response","motion"}:
                    new = current["N"].double()
                    if "response" in names:
                        row["response"] = dict(batch=k,pre=k-1,post=k,
                                               fixed_delta=new-old,stats=stats)
                        counts["response"] += 1
                    if "motion" in names:
                        pending = (old,new,current["theta"][2].double(),current["movement"][2].double(),
                                   stats,prior,current["support"]["coefficient"])
                if "motion" in names:
                    prior = current["movement"][2].double()
            old = current["N"].double() if names & {"response","motion"} else None
            if row:
                emit(k,row)
        require(next(packets,None) is None, "extra packet")
    return dict(counts=counts,excluded_pre=skipped,scope=scope,reuse=spec["reuse"],inclusion=params["inclusion"],
                addresses=addresses,support=support,consumers=params["consumers"])
