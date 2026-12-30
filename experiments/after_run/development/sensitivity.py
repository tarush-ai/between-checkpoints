# Reconstruct changes as residuals of a delta regression.
def natural_raw(k):
    buf=fetch(k)
    return t.frombuffer(buf,dtype=t.float32,count=64*U,offset=11206880 if k else 1179872).cuda().reshape(64,U)[:,ids].double()
def cost(a,b,tr,te):
    wt=w[tr,None]/w[tr].sum()
    test=w[te,None]/w[te].sum()
    x=a[tr];y=b[tr]-x
    level=(wt*x).sum(0);offset=(wt*y).sum(0)
    norm=(wt*(x-level).square()).sum(0)
    slope=div((wt*(x-level)*(y-offset)).sum(0),norm)
    valid=norm>1e-20+1e-12*(wt*x.square()).sum(0)
    delta=b[te]-a[te]
    pred=(a[te]-level)*slope
    residual=t.stack([delta,delta-offset,delta-offset-pred,delta-offset-.5*pred,delta-.5*pred])
    error=(test*residual.square()).masked_fill(~valid[None,None],0.)
    return error.sum(2),error.sum(1)
def ratio(x):
    return x[...,3]/x[...,0]
def run():
    k=timescope(1)+1
    e=allseries('energy')[k,0]
    err0=e[:,[8,9,10,12,12]]+e[:,[14,15,16,18,18]]
    total=err0.sum((0,2))
    byday=ratio(err0.sum(2))
    layers=err0.sum(0).T
    blocks=[]
    for span in (240,480,960):
        q=t.nn.functional.one_hot(k//span).double()
        per=q.T@err0.sum(2)
        sel=per[:,0]>0
        baseline=ratio(per[sel])
        blocks.append(dict(width=span,win=(baseline<1).sum(),n=sel.sum(),rates=quant(baseline),omit=dist(ratio(total-per[sel]))))
    j=t.linspace(0,len(k)-1,128,device=dev).round().long()
    order=(ar(8)[:,None]*8+rand((8,8)).argsort(1)).reshape(-1)
    draws=[ar(64),order,ar(64).reshape(2,32).T.flatten()]
    records=[];peak=[];validation=[]
    for n,q in enumerate(j.tolist()):
        date=int(k[q])
        a=natural_raw(date-1);b=natural_raw(date)
        splits=[]
        for m,o in enumerate(draws):
            fold=[]
            for u in (0,1):
                part,full=cost(a,b,o[u::2],o[1-u::2])
                fold.append(part)
                if m==0:
                    z=8+u*6
                    ref=e[q,[z,z+1,z+2,z+4]].sum(1)
                    close(ref,full[:4].sum(1))
                    validation.append((ref-full[:4].sum(1)).abs().max())
            splits.append(t.stack(fold))
        records.append(t.stack(splits))
        if n%32==0:tick('cost check '+str(n))
    r=t.stack(records)
    base=r[:,0].sum(0)
    deletion=[]
    for f in range(2):
        v=w[1-f::2];v=v/v.sum()
        deletion.append((base[f].sum(1,keepdim=True)-base[f])/(1-v)+base[1-f].sum(1,keepdim=True))
    aggregate=r.sum((0,2,4))
    return dict(n=len(k),pooled=ratio(total),per_date=quant(byday),days_better=(byday<1).sum(),each_layer=ratio(layers),
      leave_layer=dist(ratio(total-layers)),blocks=blocks,split=aggregate/aggregate[:,:1],leave_test_host=dist(ratio(t.cat(deletion,1).T)),
      dates=k[j],maxerr=t.stack(validation).max())
def nominations():
    k=timescope(21)+1
    # Require full save at the entering state and separated candidate parents.
    dates=k[(k-1)%240==0]
    available=[]
    for lo,hi in regions()[1:]:
        frame=dates[(dates>=lo)&(dates+20<hi)]
        available.append(frame)
    selected=t.cat([group[t.linspace(0,len(group)-1,n,device=dev).round().long()] for group,n in zip(available,[3,3,2])])
    rows=allseries('rows')[selected];candidate=[]
    for k0,r0 in zip(selected,rows):
        live=t.where((r0[:,0]>0)&(r0[:,8]>0))[0]
        order=live[r0[live,8].argsort(stable=True)]
        # Four rank strata, four evenly spaced rows per stratum.
        loc=t.linspace(0,len(order)-1,16,device=dev).round().long()
        assert loc.unique().numel()==16
        candidate.append(t.stack([k0.expand(16)-1,k0.expand(16),order[loc],ar(16)//4,r0[order[loc],8],r0[order[loc],7]],1))
    tensorfile('parents',t.stack(candidate))
    return dict(eligible_parents=[len(x) for x in available],selected=selected-1,rows=128,horizon=20,
                donor=None,unchanged_twin=None,treatment=None,causal_outcome=None)
save('sensitivity',dict(gain=run(),future=nominations()))
