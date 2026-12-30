"""CUDA scoring helpers for continuity across saves.
Inputs must be authenticated, complete and joined in acquisition order, on one
worker clock. Pre-save means immediately before the scheduled new arrival.
"""
import torch as t


def vec(seq):
    out=t.as_tensor(seq,device='cuda',dtype=t.float64)
    assert out.is_cuda and t.isfinite(out).all()
    return out


def percentiles(a):
    assert a.is_cuda and t.isfinite(a).all()
    s=a.flatten().sort().values
    y=[]
    for p in [50,95,100]:
        k=(s.numel()*p+99)//100
        v=s[k-1]
        assert (a<v).sum()<k and (a<=v).sum()>=k
        y.append(v.item())
    return y


def trace(rows,start,stop,train_end,anchor,obs,slots,capacity,pace,offline=None):
    """Times in seconds. Step IDs absolute. 'ack' means returned independent
    journal confirmation for that item. 'free' includes last buffer reader.
    pace in 'saturated','paced','live','fault'. Do not combine domains.
    """
    assert pace in ('saturated','paced','live','fault')
    assert anchor in (8,20,32)
    n=len(rows)
    assert 1<=n<=256
    def field(k):
        return vec([r[k] for r in rows])
    step,due,size,admit,verified,ack,free,wait=map(field,(
        'step','due','size','admit','verified','ack','free','wait'))
    assert (step.diff()==1).all() and (step%1==0).all() and (step[0]-1)%anchor==0
    assert (size>0).all() and (size%1==0).all()
    assert (due.diff()>=0).all() and (due>=start).all() and (admit>=due).all()
    assert (wait>=0).all() and (wait<=admit-due+1e-6).all()
    assert (verified>=admit).all() and (ack>=verified).all() and (free>=ack).all()
    assert free.max()<=stop and stop>start and ack.max()>start
    assert all(r['readback'] is True and r['journal'] is True for r in rows)
    # Reconcile contiguous accepted frontiers on releases, independently of bytes.
    completed=ack.cummax(0).values
    regular=step%anchor==0
    full=field('full').bool()
    assert (full[regular]).all()
    assert ((~full)|regular|(step==29052)).all()
    assert completed[-1]==ack.max()
    # Bounds on visible frontier accommodate concurrent ACKs already journaled but
    # not yet returned. Exact journal order and F/A at every receipt are separate gates.
    times=t.cat([due,admit,free,vec([stop])]).sort().values
    offered=due[None,:]<=times[:,None]
    outstanding=free[None,:]>times[:,None]
    actual=(admit[None,:]<=times[:,None])&outstanding
    physical=actual.double()@size
    assert (physical<=capacity).all() and (actual.sum(1)<=slots).all()
    assert not actual[-1].any()
    # Virtual debt cannot be suppressed by a blocked producer.
    debt=((due[None,:]<due[:,None]) & (ack[None,:]>=due[:,None])).double()@size
    d=debt[regular]
    mean=size.mean()
    saturated=(due==due[0]).all()
    if pace=='saturated':
        assert saturated and due[0]==start
    else:
        assert (due.diff()>0).all()
    verdict='unresolved'
    if pace in ('paced','live') and len(d)>=4:
        over=((d.diff()>0).unfold(0,3,1).all(1)&(d[3:]>=mean)).any()
        bound=mean if pace=='live' else vec(obs)
        stable=(~over)&(wait.max()<=.1)&(d[-1]<=d[0]+bound)
        if pace=='live' and n!=128:
            stable=stable&False
        verdict='overload' if over else 'stable' if stable else verdict
    # Worst existing debt just before a due time plus the next half-open ten
    # seconds of offered jobs. Also keep the stricter independent-peak bound.
    prior=(due[None,:]<due[:,None])&(free[None,:]>=due[:,None])
    next10=(due[None,:]>=due[:,None])&(due[None,:]<due[:,None]+10)
    assert not (prior&next10).any()
    both=prior|next10
    peak=(offered&outstanding)
    peak_bytes=(peak.double()@size).max()
    peak_slots=peak.sum(1).max()
    need_b=peak_bytes+(next10.double()@size).max()
    need_s=peak_slots+next10.sum(1).max()
    result=dict(verdict=verdict,presave=d.tolist(),wait=percentiles(wait),delay=percentiles(admit-due),
        ack=percentiles(ack-due),ordered=percentiles(completed-due),
        mean=mean.item(),unique=size.sum().item(),
        gross_Gbps=(size.sum()*8e-9/(ack.max()-start)).item(),
        pressure=bool(saturated & (actual.sum(1).max()==slots) & (wait>0).any()),
        peak_bytes=peak_bytes.item(),peak_slots=peak_slots.item(),
        paired_bytes=(both.double()@size).max().item(),paired_slots=both.sum(1).max().item(),
        reserve_bytes=need_b.item(),reserve_slots=need_s.item(),
        outage_fits=bool((need_b<=capacity)&(need_s<=slots)) if not saturated else None,
        F=step[-1].item(),A=step[full].max().item() if full.any() else (step[0]-1).item())
    if pace=='live':
        assert offline is not None and offline>0 and start<train_end<=stop
        elapsed=vec(stop)-start
        train=vec(train_end)-start
        result.update(clean_tps=(vec(n*196608)/train).item(),drained_tps=(vec(n*196608)/elapsed).item(),
                      drain=(elapsed-train).item(),flag10=bool(elapsed>1.10*offline))
    return result


def catchup(rows,begin,resume,cycle):
    """Post-fault trace. Return first cycle-aligned time back to or below
    pre-fault debt and ready age for a whole cycle, while arrivals continue."""
    a=vec([[r[k] for k in ('due','free','size')] for r in rows])
    due,free,size=a.T
    assert resume-begin>=10 and (due.diff()>0).all() and (free>=due).all()
    before=(due<begin)&(free>=begin)
    assert before.numel() and (due==begin).any()
    old=vec(begin)-t.where(before,due,vec(begin)).min()
    prior=(due[None,:]<due[:,None])&(free[None,:]>=due[:,None])
    age=due-t.where(prior,due[None,:],due[:,None]).min(1).values
    good=((prior.double()@size)<=size[before].sum())&(prior.sum(1)<=before.sum())&(age<=old)
    if len(good)<cycle:
        return None
    phase=(t.where(due==begin)[0][0])
    i=t.arange(len(good)-cycle+1,device='cuda')
    eligible=good.unfold(0,cycle,1).all(1)&((i-phase)%cycle==0)&(due[i]>=resume)
    return (due[i[eligible][0]]-resume).item() if eligible.any() else None


def intensity(train_flops,whole_flops,train_hbm,whole_hbm,reference):
    """Caller supplies *useful* numerator sums and actual DRAM read+write
    counter sums over non-overlapping ranges. No counter imputation."""
    vals=vec([train_flops,whole_flops,train_hbm,whole_hbm])
    assert (vals>0).all() and vals[1]>=vals[0] and vals[3]>=vals[2]
    ai=vals[:2]/vals[2:]
    ref=vec(reference)
    assert ref.shape==(2,) and (ref>0).all()
    return dict(useful=ai.tolist(),relative=(ai/ref).tolist())

