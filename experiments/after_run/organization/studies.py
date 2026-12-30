"""Model- and host-level summaries using the shared reductions."""
import torch as t
import measures as op

HOST_DAYS=(0,1000,2400,2880,4320,6960,9600,14400,19200,24840,29052)
GRID_PARENT='n1798142644526482000'
HOST_PARENT='n1798145073201420000'


def require_pass(test, label):
    if not test:
        raise ValueError(label)


def stack(rows):
    if not rows or any(r.keys()!=rows[0].keys() for r in rows):
        raise ValueError("missing record")
    return {key:t.stack([r[key] for r in rows]) for key in rows[0]}


def held_skill(x,y,groups):
    """Leave every member of the held token group out of a scalar fit, common slope
    across coordinates, vector intercept. Returns skill against the training mean."""
    op.require(x,y,groups)
    require_pass(x.shape==y.shape and groups.shape==(len(x),),"group support")
    x,y=x.double(),y.double()
    train=(groups[:,None]!=groups[None]).double()
    require_pass((train.sum(1)>=2).all(),"not enough training hosts")
    train=train/train.sum(1,True)
    mx,my=train@x,train@y
    a,b=x-mx,y-my
    numerator=train@(x*y).sum(1)-(mx*my).sum(1)
    denominator=train@x.square().sum(1)-mx.square().sum(1)
    beta=op.ratio(numerator,denominator)
    err=(b-beta[:,None]*a).square().sum(1)
    null=b.square().sum(1)
    return 1-op.ratio(err.sum(),null.sum())


def host_study(loadpart, publish, first_tokens):
    """A0. first_tokens is the pinned M022 host list's first column only."""
    op.require(first_tokens)
    require_pass(first_tokens.shape==(128,) and first_tokens.unique().numel()==97,"panel")
    host=t.arange(128,device=first_tokens.device)
    singleton=~(first_tokens[:,None]==first_tokens[None]).tril(-1).any(-1)
    rows=[]
    for k in HOST_DAYS:
        packet=loadpart("host"+str(k))
        report=op.cached_hosts(packet)
        before,unit,whole,after=packet['first'][:,0].double().unbind(1)
        target,final,ff,end=packet['last'][:,0].double().unbind(1)
        report["once"]=op.line(target[singleton],final[singleton])
        keep=op.cent(target).norm(dim=1).argsort(stable=True)[:-13]
        report["trim"]=op.line(target[keep],final[keep])
        report["wholeEnergy"]=op.ratio(op.cent(end).square().sum(),op.cent(target).square().sum())
        report["skill"]=t.stack([t.stack([held_skill(source,target,fold)
            for source in (before,unit,whole-unit,whole,after)]) for fold in (host,first_tokens)])
        rows.append(report)
    result=stack(rows)
    result["day"]=first_tokens.new_tensor(HOST_DAYS,dtype=t.long)
    line=result["p0_line"]
    require_pass(t.isfinite(line[-1]).all(),"endpoint degeneracy")
    require_pass((line[-1,2]+.945).abs()<.0006 and (line[-1,7]-.119).abs()<.0006,
                 "published centered geometry")
    require_pass((result["wholeEnergy"][-1]-.1384).abs()<.00006,"whole MLP energy")
    require_pass((result["skill"][-1,0,[1,4]]-line.new_tensor([.037,.996])).abs().max()<.0006,
                 "published omitted-host regression")
    publish("linehistory",result,dict(day=result["day"],line=line,once=result["once"],
            trim=result["trim"],skill=result["skill"],whole=result["wholeEnergy"]))


def grid_study(loadpart, publish, visible, expected_days, restart_days):
    """A0. The restart calendar comes from authenticated state tiers, independently
    of whether the paired training transition could be read."""
    op.require(visible,expected_days,restart_days)
    require_pass(visible.shape==(29053,) and visible.dtype==t.bool and visible.sum()==25265,
                 "visibility")
    packets=[loadpart("h"+str(lo)) for lo in range(0,29053,480)]
    data={name:t.cat([p[name] for p in packets if name in p])
          for name in ('day','joint','opt','all_res','all_opt','denom')}
    d,j=data['day'].long(),data['joint']
    require_pass(len(d)==1248 and t.equal(d,expected_days) and j.shape==(1248,9),"grid")
    require_pass(j[:,-1].sum()==64 and j[-1,6]==127 and t.equal(j[:,2],j[:,6]),"parent counts")
    full=t.isin(d,restart_days)
    support=data["opt"][:,0,0,0,0].isfinite()
    require_pass(t.equal(support,full & (d>0) & visible[(d-1).clamp_min(0)])
                 and support.sum()==101,"restart support")
    calendar=op.schedules(d,j[:,[0,1,2,6]]>64,full,visible)
    require_pass(t.equal(calendar["observedFirst"],d.new_tensor([6920,19640,24660,24660])),
                 "published first dates")
    publish("clocks",dict(day=d,counts=j,support=support,**calendar),
            {k:v for k,v in calendar.items() if k.endswith(("First","Entry","Exit"))})
    pop=op.population(data)
    # Aggregate peaks at the available restart visits only. Neither infer
    # permanent membership nor assign a 'class' from a threshold.
    f=pop["features"]
    biggest,at=f[:,:,:,1].max(0)
    peakdate=pop["day"][at]
    hit=pop["over_half"]
    gaps=(~visible).long().cumsum(0)[pop["day"]].diff()==0
    enter=((~hit[:-1])&hit[1:]&gaps[:,None,None]).sum(0)
    exit0=(hit[:-1]&(~hit[1:])&gaps[:,None,None]).sum(0)
    top=biggest.argsort(1,descending=True)[:,:8]
    publish("allaxes",dict(**pop,maximum=biggest,dateOfMaximum=peakdate,entries=enter,exits=exit0),
        dict(visits=len(pop["day"]),top=top,peak=biggest.gather(1,top),
             majority=hit.any(0).sum(1),both=((enter>0)&(exit0>0)).sum(1),
             nearWithoutMajority=((biggest>=30)&~hit.any(0)).sum(1)))


def geometry_day(paths,ids,init,previous=None):
    """A1. paths [slice,eligible,coordinate] in up, gate, down order.
    init and previous are matching [3,2,384] target rows. No gap interpolation."""
    op.require(paths,ids,init)
    require_pass(paths.shape==(3,23521,384) and ids.shape==(23521,) and
                 (ids[1:]>ids[:-1]).all() and init.shape==(3,2,384),"dictionary")
    selected=t.isin(ids,ids.new_tensor([8999,24407]))
    require_pass(selected.sum()==2,"excluded focal address")
    x=paths[:,selected].double()
    u=op.unit(x)
    axes=ids.new_tensor([315,343,270],dtype=t.long)
    loading=u[:,:,axes].square().sum(-1)
    out=dict(vectors=x.float(),norm=x.norm(dim=2),loading=loading,
             cosInit=(u*op.unit(init.double())).sum(2),
             dotPair=(u[:,0]*u[:,1]).sum(-1),distanceInit=(x-init.double()).norm(dim=2),
             cosInside=t.einsum('sud,tud->ust',u,u))
    # Compare to the full eligible population without materializing its Gram matrix.
    mag=paths.double().norm(dim=2)
    mass=op.ratio(paths[:,:,axes].double().square().sum(-1),mag.square())
    for key,value in (("norm",mag),("loading",mass)):
        z=value[:,None,:]
        a=value[:,selected,None]
        out[key+"Larger"]=(z>a).sum(-1)
        out[key+"Tied"]=(z==a).sum(-1)
        out[key+"Valid"]=t.isfinite(value).sum(-1)
    if previous is not None:
        op.require(previous)
        out["turn"]=t.stack([op.turning(old,cur) for old,cur in zip(previous,x)])
    else:
        out["turn"]=x.new_full((3,5),t.nan)
    return out


def bio_day(k,buf,visible,ids,checked,native_row):
    """A2. Use only the pinned reader's discovery view. Return separate state
    and update records. Never export per-host terms or source labels."""
    op.require(visible,ids)
    require_pass(0<=k<29053 and visible[k] and ids.shape==(23521,),"state")
    keep=t.isin(ids,ids.new_tensor([8999,24407]))
    require_pass(keep.sum()==2 and (ids[1:]>ids[:-1]).all(),"focal addresses")
    get,p,info=checked(k,buf)
    sites=t.cat(p)
    require_pass(sites.shape==(240,len(ids)),"site support")
    state=dict(w=ids.new_tensor(k),sites=sites[:,keep].float())
    if k==0 or not visible[k-1] or info is None:
        return state,None
    seq,source,live,position,ce,f,e,arg,clip=native_row(k,get,buf)
    op.require(seq,source,live,position,ce,f,e,arg,clip)
    require_pass((e>=0).all() and live.any(),"sensitivity")
    loc=arg & 131071
    starts=loc%2048==0
    power=get("A2").reshape(2,24576)[:,ids]
    peak=get("legacy")[:147456].view(2,16,3,1536)[:,:,1].reshape(2,24576)[:,ids]
    rows=loc[:,keep]//2048+ids.new_tensor([[0],[48]])
    pos=loc[:,keep]%2048
    slices=t.stack([get(n).reshape(3,24576)[:,ids[keep]] for n in
                    ("grad","theta","movement","alignment","moment1","moment2")])
    return state,dict(u=ids.new_tensor(k),loc=loc[:,keep],token=seq[rows,pos],
        start=starts[:,keep],sameSite=loc[:,keep].diff(dim=1).squeeze(1)==0,
        polarity=1-2*(arg[:,keep]>>17),peak=peak[:,keep],power=power[:,keep],
        eligible=live[rows],sampleN=live.sum(),sampleSum=f[live][:,keep].double().sum(0),
        sensitivity=e[live][:,keep].double().sum(0),
        powerLarger=(power[:,None,:]>power[:,keep,None]).sum(-1),
        peakLarger=(peak[:,None,:]>peak[:,keep,None]).sum(-1),
        populationStarts=starts.sum(-1),slices=slices,clip=clip)


def clean_day(packet,expected):
    """B1. Gate comparisons use the original FP32 arithmetic. Keep private
    current-date host operands on device to compare with the next visible date."""
    A,S,peak,rare,P=(packet[s] for s in ("start","scale","peak","rare","parts"))
    op.require(A,S,peak,rare,P,expected)
    require_pass(A.shape==(128,16,384) and P.shape==(128,33,384),"clean shapes")
    axes=A.new_tensor([315,343,270],dtype=t.long)
    a=A.index_select(-1,axes)
    require_pass(S.isfinite().all() and (S>0).all() and A.isfinite().all(),"scale")
    large=a.abs()>100*S
    end=a[:,[0,15]].abs().amax(1,True)
    individual=large & peak.index_select(-1,axes) & (a.abs()>end)
    prop=a.new_tensor([-.48577985167503357,.32961806654930115])
    stable=(a[:,:,1:]/a[:,:,:1]/prop-1).abs().lt(.2).all(-1)
    joint=individual.all(-1) & stable & rare
    across=individual[:,6:14].all(1)
    allhit=joint[:,6:14].all(1)
    counts=t.cat([across.sum(0),large[:,6:14].all(1).sum(0),allhit.sum().view(1)])
    require_pass(t.equal(counts,expected[:7]),"M022 parity")
    # P order is embedding, attention0, MLP0, ... attention15, MLP15.
    R=P[:,:32].sum(1)
    require_pass(t.allclose(R+P[:,32],A[:,-1].double(),rtol=1e-6,atol=1e-6),"closure")
    out=dict(counts=counts,medianRatio=(A.abs()/S).median(0).values,
             above=(A.abs()>100*S).sum(0),hit=allhit,individual=across,
             gates=t.stack([large,peak.index_select(-1,axes),a.abs()>end],-1),
             stable=stable,rare=rare)
    on=t.zeros(384,dtype=t.bool,device=A.device)
    on[axes]=True
    for label,m in (("trio",on),("rest",~on),("full",on|~on)):
        q=P[:,:,m]
        x=R[:,m]
        early,late=packet["unit5"][:,m],packet["unit15"][:,m]
        out[label+"Line"]=op.line(x,late)
        out[label+"Whole"]=op.ratio(op.cent(x+q[:,32]).square().sum(),op.cent(x).square().sum())
        parts=t.cat([q[:,:12],early[:,None],q[:,12:13]-early[:,None],q[:,13:32]],1)
        for name,value in op.account(parts,x).items():
            out[label+name]=value
        line=op.unit(late[late.square().sum(-1).argmax()])
        stages=t.cumsum(q[:,:32],1)
        out[label+"Projection"]=op.ratio((op.cent(stages)@line).square().sum(0),
                                         op.cent(stages).square().sum((0,2)))
    return out


def crossing_counts(previous,current):
    """Local threshold and entrants by depth, not joint M022 successes.
    Memory is bounded by one chronological pair of 128-host packets."""
    a,s=previous["start"].abs(),previous["scale"]
    b,h=current["start"].abs(),current["scale"]
    f=op.frozen(a,s,b,h)
    x,y=f["before"],f["after"]
    valid,logs=f["valid"],f["logs"]
    enter=valid & ~x & y
    exit0=valid & x & ~y
    return dict(valid=valid.sum(0),undefined=(~valid).sum(0),
                enter=enter.sum(0),exit=exit0.sum(0),
                shrink=(enter & (logs[0]<0) & (logs[1]<0)).sum(0),
                fpBoundary=((x!=(a>100*s))|(y!=(b>100*h))).logical_and(valid).sum(0),
                paths=t.stack([t.stack([(event & (f["cell"]==code)).sum(0)
                                         for code in range(4)]) for event in (enter,exit0)]))
