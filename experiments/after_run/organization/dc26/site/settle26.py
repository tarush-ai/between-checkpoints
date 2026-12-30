from readback26 import *
from score26 import fields
def weighted(v,mask):
    # v: W,H,T,M,task,K. mask W,H,T,task
    return (v*mask[:,:,:,None,:,None]).sum((0,1,2))/mask.sum((0,1,2)).clamp_min(1)[:,None]
def win(z):
    # Compute first consecutive qualifying pair directly from all pair starts.
    a=z[:-1]&z[1:]
    return t.where(a.any(0),a.long().argmax(0),99)
def onset_count(o,u,methods):
    def present(x):return (x>0)&(x<99)
    # Compare within each window and hook. Left-boundary detection is a valid upper bound on first appearance.
    v=present(u)[:,:,None,:]&(o<99)
    lead=v&((u[:,:,None,:]-o)>=2)
    def flips(a,b):
        ix=T([0,0,1],I);iy=T([1,2,2],I)
        ov=present(a)&present(b)
        support=ov[...,ix]&ov[...,iy]
        x=a[...,ix]-a[...,iy];y=b[...,ix]-b[...,iy]
        return support,support&(x*y<0)&((x-y).abs()>=2)
    def read(x):return o[:,:,methods.index(x)]
    swap={}
    for a,b in [('residual','frozenProbe'),('tuned','frozenTuned'),('J0','frozenJ0'),('J1','frozenJ1'),('J2','frozenJ2'),('J3','frozenJ3'),('J0','J2'),('J1','J3')]:
        n,p=flips(read(a),read(b));swap[a+'-'+b]=[n.sum(),p.sum()]
    s1,p1=flips(read('J0'),read('J2'));s2,p2=flips(read('J1'),read('J3'))
    same=T([methods.index(k) for k in ('residual','linear','nonlinear','identity','identityFit','tuned','tunedFit','J0','J2','SAE','SAELens')],I)
    xy=o[:,:,same];early=xy[:,0];late=xy[:,1]
    eligible=present(early)&present(late)
    spread=t.where(present(early),early,0).amax(1)-t.where(present(early),early,99).amin(1)
    eligible&=(present(early).sum(1)>=2)[:,None]
    larger=(early-late).abs()>spread[:,None]
    return dict(leads=lead.sum(),comparable=v.sum(),by_method=lead.sum((0,1,3)),swap=swap,joint=[(s1&s2).sum(),(p1&p2).sum()],
       interface=[eligible.sum(),(larger&eligible).sum()],left=(o==0).sum(),absent=(o==99).sum(),interior=present(o).sum(),
       useLeft=(u==0).sum(),useAbsent=(u==99).sum(),useInterior=present(u).sum(),lead_examples=lead.nonzero()[:16])
def convergence(rows):
    out=[]
    for a in rows:
        q=a['timing'];v=T(q['curve'])
        val=v[:,:,1]
        ep=val.argmin(0)
        last=((val[-1]/val[-2]-1).abs()<.02)&(val[-1]<1)
        m=q['quality']
        loss=T(m['ce'])
        ms=T(m['mse'])
        ratios=t.where(loss[3].abs()>.001,1-loss[:3]/loss[3],0)
        out.append(t.stack([last.double(),ep+1,val[0],val.amin(0),ms,T(m['alignment']),v[-1,:,2],v[-1,:,3],
            ratios.mean(0),loss[3],loss[4],loss[5],loss[6],loss[0]],-1))
    return t.stack(out)
def evaluate(ws,parents):
    order=ws[0]['order'];fields0=ws[0]['fields'];n=len(ws);m=len(order)
    assert all(w['order']==order and w['fields']==fields0==fields and len(w['rows'])==42 for w in ws)
    assert len(set(w['start'] for w in ws))==n
    rows=[r for w in ws for r in w['rows']]
    tr=[r for w in ws for r in w['traces']]
    def read(key,kind=F):
        v=T([r[key] for r in rows],kind)
        return v.view(n,21,2,*v.shape[1:]).transpose(1,2)
    def history(key,kind=I):
        v=T([r[key] for r in tr],kind)
        return v.view(n,2,*v.shape[1:])
    ok=read('eligible',t.bool)
    assert t.equal(ok,history('visits',t.bool))
    z=read('scores')/1e7
    assert (z[...,11]>=0).all() and (z[...,12]>=0).all() and (z[...,15]>=0).all()
    assert (z[...,3]+z[...,4]-z[...,2]).abs().amax()<=1.01e-7
    assert (z[...,10]+z[...,11]-read('oracle')[:,:,:,None,:,9]).abs().amax()<=1.01e-7
    # Recompute all onsets without using the sequential sweep detector.
    dec=((z[...,:2]>=.75).all(-1)&ok[:,:,:,None]).movedim(2,0)
    onset=win(dec)
    assert t.equal(onset,history('onset'))
    use=win(read('use',t.bool).movedim(2,0))
    assert t.equal(use,history('utilityOnset'))
    means=weighted(z,ok)
    pair=tr[0]['pair']
    ids=T([order.index(p) for p in pair],I)
    eq=history('reg',F).sum(-1)/1e7/256
    ref=(z[:,:,:,ids,:,12]*ok[:,:,:,None]).sum(2)
    regerr=(ref-eq).abs().max()
    assert regerr<2e-6
    hit=history('hits');switch=history('switches')
    assert (hit[...,0]<=switch[:,:,None]).all()
    miss=switch[:,:,None]-hit[...,0]
    assert t.equal(history('miss').sum(-1),miss[:,:,ids])
    # Compare the primary readout with all alternatives. Baselines recorded individually.
    native=order.index('nativePair');hybrid=order.index('hybrid')
    competitors=[k for k,v in enumerate(order) if v not in ('hybrid','prefix','coin','shuffled','doseNorm','lastEdit')]
    alternatives=[i for i in competitors if i not in [native,order.index('products'),order.index('writeLens'),order.index('writes')]]
    def best(d,allowed,method):
        values,ix=d[allowed].min(0)
        return dict(method=method,regret=d[order.index(method)],rival=[order[allowed[k]] for k in ix.tolist()],
                    best=values,absolute=values-d[order.index(method)],defined=values>0,
                    relative=t.where(values>0,1-d[order.index(method)]/values,0))
    aggmiss=miss.sum((0,1))
    sc=best(means[...,12],alternatives,'nativePair')
    mc=best(aggmiss.double(),competitors,'hybrid')
    sav=order.index('SAE');frozen=order.index('frozenBoth');sparse=order.index('cold20')
    gain=miss[:,:,sparse]-miss[:,:,sav]
    quality=convergence(rows)
    complete=quality[:,0,0].bool().view(n,21,2).all(1)
    qmask=complete[:,:,None]&(switch>0)
    schedules={}
    for k in tr[0]['schedules']:
        a=[r['schedules'][k] for r in tr]
        schedules[k]={field:T([x[field] for x in a],I).sum(0) for field in ('true','brief','derivative','coarse')}
        schedules[k]['calls']=T([x['calls'] for x in a],I).sum()
    full=history('resolved').sum((0,1))
    exact=history('exact').sum((0,1))
    assert t.equal(full,schedules['dense']['true']) and t.equal(exact,schedules['dense']['derivative'])
    costs=[cost(w) for w in ws]
    price=t.stack([a['components'] for a in costs]).sum(0)
    common=t.stack([a['forward'] for a in costs]).sum()
    oracle=t.stack([a['oracle'] for a in costs]).sum()
    triggered=history('brief').sum((0,1))
    timing=T([r['timing']['fit'][-1] for r in rows])
    calibration=read('clean')[:,:,:, :,1]
    assert (~ok|((calibration[...,0]>=.75)&(calibration[...,1]>.02)).all(-1)).all()
    # A second independent count of direction and eligibility totals from non-transposed rows.
    gate=T([r['eligible'] for r in rows],t.bool)
    f=T([r['scores'] for r in rows])/1e7
    check=t.stack([f[gate[:,j],:,j,:].mean(0) for j in range(3)],1)
    assert t.allclose(check,means,atol=1e-9,rtol=0)
    # Per-window held winners. Entire support is still in the state table.
    awards=[]
    for i,w in enumerate(ws):
        a=weighted(z[i:i+1],ok[i:i+1])
        awards.append(dict(start=w['start'],qualified=ok[i].sum((0,1)),best=best(a[...,12],alternatives,'nativePair'),
            methods=a[...,12],price=costs[i],exact=history('exact')[i].sum(0),resolved=history('resolved')[i].sum(0),
            events=switch[i].sum(0),miss=miss[i].sum(0)))
    # Equal two-number reader payload and measured marginal device time with the same shared representation pass.
    marginal=price.sum(1)
    # Two output scores at identical batch size and fixed action count, in-memory only.
    # The reader and oracle have already been executed. The ledger charges shared work once per contestant.
    shared=common+oracle+t.stack([a['spare'] for a in costs]).sum()
    actual=marginal+shared
    worst=t.stack([a['worst'] for a in costs]).amax(0)
    two=[k for k in alternatives if order[k] in ('logits','logitsFit','identity','identityFit','attention','tuned','J0','J2','jacobian')]
    under=[k for k in two if bool(actual[k]<=actual[native])]
    budget=dict(total=actual,increment=marginal,slowest=worst,per_visit_record=2*2304*8,
                readers=[order[k] for k in under],matched=best(means[...,12],under,'nativePair') if under else None,
                dominates={order[k]:(means[k,:,12]<=means[native,:,12])&(worst[k]<=worst[native]) for k in under})
    score_by_state=z[...,12]
    eligible_score=score_by_state[:,:,:,competitors]
    best_state=eligible_score.amin(3,True)
    winners=((eligible_score==best_state)&ok[:,:,:,None]).sum((0,1,2))
    budget.update(winners={order[k]:winners[i] for i,k in enumerate(competitors)})
    frontier=[]
    for j in range(3):
        subset=T(competitors,I)
        r=means[subset,j,12];c=marginal[subset]
        weak=(r[:,None]<=r)&(c[:,None]<=c)
        strict=(r[:,None]<r)|(c[:,None]<c)
        front=~(weak&strict).any(0)
        frontier.append([order[k] for k in subset[front].tolist()])
    return dict(windows=[w['start'] for w in ws],order=order,fields=fields,support=ok.sum((0,1,2)),enrolled=n*42,
      scores=means,unconditional=z.mean((0,1,2)),by_hook=t.stack([weighted(z[:,i:i+1],ok[:,i:i+1]) for i in range(2)]),
      native=sc,hybrid=mc,prior=means[-1,:,12],frozenDelta=means[frozen,:,12]-means[sav,:,12],matches=hit.sum((0,1)),miss=aggmiss,
      onsets=onset_count(onset,use,order),resolved=full,exact=exact,brief=triggered,schedules=schedules,switches=switch.sum((0,1)),
      SAE=dict(complete=complete.sum(),windows=2*n,qualified=qmask.sum(),better=((gain>0)&qmask).sum(),delta=gain,total=gain.sum((0,1)),
        convergence=quality.mean((0,1)),converged=quality[:,:,0].sum(0),n=len(rows),time=timing.sum(),mean=timing.mean(),
        max_restore=T([r['timing']['quality']['restore'] for r in rows]).max()),
      oracle=weighted(read('oracle').unsqueeze(3),ok)[0],directions=weighted(read('sketch'),ok),byWindow=awards,
      max_error=read('check').amax(),noop=read('parity').amax(),regret_check=regerr,
      expenses=price,budget=budget,common=common,oracleTime=oracle,frontier=frontier,analysis_s=T([w['elapsed'] for w in ws]).sum(),
      sensitivity=sensitivity(ws,pair,parents))
def run(item):
    win=[];controls=[];parents=[]
    for k in item['refs']:
        if not k.startswith('w'):continue
        z=receipt(k)
        assert z['restored']==z['anchors'][str(z['parent'])]
        assert len(z['windows'])*21==z['models']
        for w in z['windows']:
            if w['start'] in item['quiet']:controls.append(w)
            else:win.append(w);parents.append(z['parent'])
    assert len(win)==12 and len(controls)==3
    result=evaluate(win,parents)
    result['quiet']=[dict(start=w['start'],traces=[{k:a[k] for k in ['qualified','resolved','exact','switches','brief']} for a in w['traces']]) for w in controls]
    result['inline']=timing()
    import chart26
    result['plots']=[chart26.plot(result),chart26.calendar(result)]
    return result
