from readers26 import *
def summary(v):
    assert v.isfinite().all()
    return (v.double()*1e7).round().long()
fields=['decode0','decode1','covered','correct','wrong','unsafe','gain','margin','harm','tv','utility','regret','fixed205','wrongCost','disagree','allRegret']
def pick(a,k):
    if k.ndim>a.ndim-1:a=a.expand(*k.shape,a.size(-1))
    return a.gather(-1,k[...,None]).squeeze(-1)
def held(v):return v.reshape(3,768,*v.shape[1:])[:,512:]
def sign(a):return (a>.001).long()-(a<-.001).long()
def diagnostics(p,out,slopes,half,est,idx):
    ix=p['y'][:,None].expand(-1,2)
    d0,d1=pick(slopes,ix.expand(2,-1,-1)).unbind(0)
    ht=held(pick(half,ix))
    true=held(out[:,:,0])
    pred=t.stack([held(d0),held((d0+d1)/2),held(d0*.5),held((3*d0+d1)*.125),
        est[idx.index('products'),...,2:],est[idx.index('doseNorm'),...,2:]])
    obs=t.stack([true,true,ht,ht,true,true])
    measured=sign(obs)!=0
    def reduce(x):return x.double().mean((-1,-2))
    return t.stack([reduce((pred-obs).abs()),reduce(measured),reduce(measured&(sign(pred)==sign(obs))),
        reduce(measured&(sign(pred)==-sign(obs))),reduce(sign(pred)==0)],-1)
def evaluate(p,x,methods,past,slopes,half):
    n=3*768;y=p['y'];a,b=labels(x)
    assert all(v.shape==(3,768,4) for v in methods.values())
    # Previous exact outcomes are explicitly privileged baselines. Never a training feature.
    hist=t.zeros_like(a[:,:2]) if past is None else past
    methods['lastEdit']=hist.repeat(1,2).view(3,768,4)
    ix=list(methods)
    z=t.stack(list(methods.values()))
    assert z.isfinite().all()
    cal=z[:,:,256:512,2:];est=z[:,:,512:]
    target=held(y);ex=held(x);value=held(a);best=value.max(2)
    da=est[...,:2].argmax(-1)
    score,k=est[...,2:].max(-1)
    cut=cal.max(-1).values.sort(-1).values[...,51:52]
    fixed=score.argsort(dim=-1,descending=True,stable=True).argsort(-1)<205
    choose=score>=cut
    choose[ix.index('prefix')]=False
    if past is None:choose[-1]=False
    else:choose[-1]&=score[-1]>.001
    choice=t.where(choose,k,2)
    win=da==target
    u=pick(value,choice);r=best.values-u
    fixedu=pick(value,t.where(fixed,k,2))
    e=t.stack([pick(ex[...,j],k) for j in range(4)])
    def avg(v):return v.double().mean(-1)
    correct=k==target
    cols=[avg(win&(target==j))*2 for j in (0,1)]
    cols+=[avg(choose),avg(choose&correct),avg(choose&~correct),avg(choose&(e[2]>.0005))]
    cols.extend(avg(v*choose) for v in e)
    cols.extend([avg(u),avg(r),avg(best.values-fixedu),avg(-e[0]*choose*~correct),avg(choice!=best.indices),avg(best.values-pick(value,k))])
    scores=t.stack(cols,-1)
    # Independent reconstruction without value or pick. Check each individual decision before reduction.
    alt=t.where(ex[...,2]>.0005,t.minimum(ex[...,0],t.full_like(ex[...,0],-.001)),ex[...,0])
    op=alt.amax(-1).relu()
    got=(alt*(choice[...,None]==ar(2))).sum(-1)
    equal=op-(alt*(k[...,None]==ar(2))).sum(-1)*fixed
    assert t.equal(got,u) and t.equal(op,best.values) and t.equal(equal,best.values-fixedu)
    assert (r>=0).all() and (fixed.sum(-1)==205).all()
    true=ex[ar(3)[:,None],ar(256),target];false=ex[ar(3)[:,None],ar(256),1-target]
    eligible=(true[...,0]>.001)&(true[...,1]>.02)&(true[...,2]<=.0005)
    st=t.stack([*true[...,:4].unbind(-1),*false[...,:4].unbind(-1),eligible.double(),best.values,ex[...,0,5],ex[...,1,5]],2)
    comp=competence(x,y)
    cc=comp[:,1]
    success=x[ar(n),y].view(3,768,7)[:,256:512]
    good=(success[...,0]>.001)&(success[...,1]>.02)&(success[...,2]<=.0005)
    qualified=((cc[...,0]>=.75)&(cc[...,1]>.02)).all(1)&t.stack([(good&(y.view(3,768)[:,256:512]==d)).any(1) for d in [0,1]]).all(0)
    om=st.view(3,128,2,12).mean(2)
    se=om.std(1)/128**.5
    full=om.mean(1)
    use=qualified & (full[:,9]-1.96*se[:,9]>.001)&(full[:,2]+1.96*se[:,2]<=.0005)&(full[:,1]-1.96*se[:,1]>.02)
    # Historical on-line sign prediction from current measurements only. No unsafe unpenalized effect is rewarded.
    zero=sign(held(pick(slopes[0],y[:,None].expand(-1,2))))
    rec=dict(eligible=qualified,use=use,clean=comp,oracle=full,se=se,parity=x[:,0,6].max(),
             scores=summary(scores),sketch=diagnostics(p,x,slopes,half,est,ix))
    trace=dict(sign=sign(ex[...,0]),d=zero,flag=qualified,choice=choice,eq=equal,pred=sign(est[...,2:]),
      utility=sign(value[...,:2]),acc=scores[...,:2].amin(-1)>=.75,use=use,decode=da,regret=r)
    return rec,trace,a[:,:2],ix
def onset(a):
    return t.where(a[1:]&a[:-1],ar(len(a)-1).view(-1,*[1]*(a.ndim-1)),99).amin(0)
def changes(x):return (x[1:]*x[:-1])==-1
def trace_report(rows,methods,start):
    r={k:t.stack([a[k] for a in rows]) for k in rows[0]}
    n=len(rows);ok=r['flag'];support=ok[1:]&ok[:-1]
    resolved=changes(r['sign'])&support[...,None,None]
    derivative=(r['d']==r['sign'])
    exact=resolved&derivative[1:]&derivative[:-1]
    # Consecutive endpoint match, one event per use per adjacent interval.
    event=changes(r['utility'])&support[...,None,None]
    called=r['pred']==r['utility'][:,None]
    hit=event[:,None]&called[1:]&called[:-1]
    fp=(changes(r['pred'])&support[:,None,: ,None,None])&~hit
    origins=onset(r['acc']&ok[:,None]);use=onset(r['use'])
    def sums(a):return a.sum((-1,-2,0))
    # Brief true ABA episodes, both signs resolved in the same use.
    brief=resolved[1:]&resolved[:-1]
    # Select two adjacent pairs plus one extra point. Activity signal uses only panel readouts.
    steps=ar(n)
    signals=(r['decode'][1:,methods.index('nativePair')]!=r['decode'][:-1,methods.index('nativePair')]).float().mean((1,2))
    def activity(signal):
        ix=t.cat([signal.topk(min(2,len(signal))).indices[:,None]+ar(2),],0).flatten()
        return steps[t.isin(steps,ix)|(~t.isin(steps,ix)).long().cumsum(0).le(5-ix.unique().numel())]
    schedules={'fifth':steps[::5],'ends':steps[[0,-1]],'dense':steps,'mid':steps[(steps-n//2).abs()<=2],
      'random':at(n,26000+start)[:5].sort().values,'activity':activity(signals),'lagged':activity(t.cat([signals.new_zeros(1),signals[:-1]])),'none':steps[:0]}
    reports={}
    for label,ids in schedules.items():
        seen=t.isin(steps,ids)
        matched=seen[:-1]&seen[1:]
        trip=matched[:-1]&matched[1:]
        # A coarse sign change without the registered exact two-visit bracket is a separate false visit.
        observations=r['sign'][ids]
        det=changes(observations)
        connected=ok.logical_not().long().cumsum(0)[ids]
        valid=(connected[1:]==connected[:-1])&ok[ids[:-1]]
        detected=det&valid[...,None,None]
        caught=sums(resolved&matched[:,None,None,None])
        reports[label]=dict(indices=ids,true=caught,coarse=sums(detected)-caught,brief=sums(brief&trip[:,None,None,None]),
           derivative=sums(exact&matched[:,None,None,None]),width=ids.diff(),calls=len(ids))
    matches=t.stack([sums(hit),sums(fp)],-1)
    # Family-paired sensitivities. Hold only totals per task and original family.
    selected=[methods.index(m) for m in ['nativePair','logits','SAE','frozenBoth','hybrid','tuned','linear','attentionFit']]
    eq=r['eq'][:,selected]
    miss=event[:,None]&~hit[:,selected]
    aggregate=(eq*ok[:,None,:,None]).reshape(n,len(selected),3,128,2).sum((0,-1))
    missed=miss.view(n-1,len(selected),3,128,2,2).sum((0,-1,-2))
    counts=ok.sum(0)
    # Full disagreements between families of instruments, including abstention.
    a=r['choice'][:,selected]
    clash=(a[:,:,None]!=a[:,None,:])&ok[:,None,None,:,None]
    return dict(onset=origins,utilityOnset=use,qualified=counts,visits=ok,
        reg=summary(aggregate),miss=missed,pair=[methods[q] for q in selected],disagreement=clash.sum((0,-1)),
        switches=sums(event),hits=matches,resolved=sums(resolved),exact=sums(exact),brief=sums(brief),schedules=reports,
        n=n,start=start)
