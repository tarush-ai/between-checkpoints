"""Absent answers. Signed association, absolute spill, physical scores and state partition."""
from bench18 import *
from imprint17 import effect,diagnose
HEAD='transformer.ff_out.weight'
@t.no_grad()
def book(B):
    k=B.k;tr=B.tr
    allowed=ar(50279)[~B.seen[:50279]]
    assert len(allowed)>=1024
    labels=allowed[at(len(allowed),178880+k)[:1024]].view(512,2)
    ids=labels.flatten()
    other=ar(50279)[~t.isin(ar(50279),ids)]
    order=other[at(len(other),178881+k)]
    def contexts(keys,seed,count,n):
        ix=t.randint(2048,len(order),(512,1,count,n),generator=gen(seed+k),device=D)
        word=keys[:,:,None,None].expand(-1,-1,count,1)
        return t.cat([order[ix].expand(-1,2,-1,-1),word],-1).flatten(0,2)
    cue=order[:1024].view(512,2);fake=order[1024:2048].view(512,2)
    fit=effect(tr,contexts(cue,178882,3,5)).mean(2)
    tests=[contexts(q,178883,4,13) for q in (cue,fake)]
    direction=t.where(fit[:,0]>fit[:,1],1.,-1.).double()
    for step in range(1,21):
        b,m=h.data(k+step)
        assert not t.isin(b['input_ids'],ids).any()
    return labels,tests,direction,len(allowed)
@t.no_grad()
def sample(B,labels,tests,full=False,baseline=None):
    tr=B.tr;w=model(tr)
    p=B.params[HEAD]
    read=p[labels[:,0]].double()-p[labels[:,1]].double()
    views=[];ctrl=[];sel=[]
    for j,query in enumerate(tests):
        z=effect(tr,query)
        y=(z*read[:,None,None,:]).sum(-1)*T([1,-1])[None,:,None]
        views.extend([y.mean((1,2)),(y>0).double().mean((1,2))])
        ctrl.append((y>0).double().mean((0,2)))
        if full:
            # Predeclared first context per direction in the first 64 families.
            lp=dist(w,z[:64,:,0].reshape(-1,384).float())
            sel.append(lp.float())
    metrics={}
    if full:
        lp=t.stack(sel)
        score=lp[:,ar(128),labels[:64].flatten()].double().view(2,64,2)
        metrics.update(logp=score.mean(1),target_mean=score.mean((1,2)))
        if baseline is not None:
            tv=(lp.double().exp()-baseline.double().exp()).abs().sum(-1)/2
            metrics.update(tv=tv.mean(1),maximum=tv.amax(1))
    return t.stack(views,1)[:,[0,2,1,3]],t.stack(ctrl),metrics,t.stack(sel) if full else None
def run(B):
    tr=B.tr;k=B.k
    B.anchor(lambda i:None)
    labels,tests,d,eligible=book(B)
    ids=labels.flatten()
    p=B.params[HEAD]
    def slots():
        st=tr.optim.state[p]
        return [a.detach()[ids].clone() for a in (p,st['exp_avg'],st['exp_avg_sq'])]
    w0,m0,v0=slots()
    def create(x):return (-.55*v0.double().sqrt()*t.stack([x,-x],1).flatten(0,1)).float()
    P=create(d);M=create(d.roll(117,0))
    assert restore.bits(P.abs(),M.abs())
    assert memory.feasibility(P,v0,k,.9,.95)['feasible'].all()
    start=sample(B,labels,tests,True)
    tape={};moves={};visits={};hold={};choice={};physical={}
    grid=[1,2,5,10,20]
    def arm(name,n):
        B.reset(name,n)
        st=tr.optim.state[p]
        full=name not in ('one','gate5')
        patch={'clean':m0,'sham':m0,'reverse':-P,'shuffle':M,'weak':P/32,'weak_reverse':-P/32,'weak_shuffle':M/32}.get(name,P)
        with t.no_grad():
            if name!='clean':st['exp_avg'][ids]=patch
            if name=='reset':st['exp_avg'][ids]=m0
            assert restore.bits(slots()[0],w0) and restore.bits(slots()[2],v0)
            assert t.equal(sample(B,labels,tests)[0],start[0])
        vals=[];directions=[];checks=[]
        for i in range(1,n+1):
            match=name in ('clean','sham','reset')
            B.step(i,match=match,trace=i==1)
            with t.no_grad():
                if i==1:
                    current=slots()
                    if name=='clean':
                        hold.update(head=current,rest=memory.snapshot(tr))
                    if name in ('one','gate5','plant','weights','moments'):
                        first=h.ref.state(tr)
                        if name=='one':hold['plant']=first
                        assert first==hold['plant']
                    # Unchanged parameters and moments off target at the injection step.
                    post=memory.snapshot(tr)
                    mask=t.ones(50304,device=D,dtype=t.bool);mask[ids]=False
                    for field in post:
                        for tag,a in post[field].items():
                            b=hold['rest'][field][tag]
                            if tag==HEAD and field in ('weights','m'):a,b=a[mask],b[mask]
                            assert restore.bits(a,b)
                    del post
                    moves[name]=(current[0].double()-hold['head'][0]).norm()
                    if name=='weights':
                        st['exp_avg'][ids]=hold['head'][1];st['exp_avg_sq'][ids]=hold['head'][2]
                    if name=='moments':p[ids]=hold['head'][0]
                if i in grid:
                    a,c,meta,lp=sample(B,labels,tests,i==20,hold.get('full'))
                    if name=='clean' and i==20:hold['full']=lp
                    vals.append(a);directions.append(c);checks.append(meta)
            tick()
        B.end()
        if not full:
            assert moves[name]>0 and t.stack(vals).isfinite().all()
            hold[name]=t.stack(vals)
            if name=='gate5':assert t.equal(hold['one'][0],hold['gate5'][0])
            return
        tape[name]=t.stack(vals)
        choice[name]=t.stack(directions)
        physical[name]=checks[-1]
    arm('clean',20)
    arm('sham',20)
    arm('one',1)
    arm('gate5',5)
    arm('reset',20)
    names=['plant','weights','moments','reverse','shuffle','weak','weak_reverse','weak_shuffle']
    for r in at(len(names),314260+k).tolist():arm(names[r],20)
    assert t.equal(tape['clean'],tape['sham']) and t.equal(tape['sham'],tape['reset'])
    assert t.equal(tape['plant'][:3],hold['gate5'])
    assert t.equal(tape['weights'][0],tape['plant'][0]) and t.equal(tape['moments'][0],tape['clean'][0])
    tests_out=[]
    for tag in ('strong','weak'):
        group=['plant','reverse','shuffle'] if tag=='strong' else ['weak','weak_reverse','weak_shuffle']
        combined=t.stack([tape[q] for q in ['clean','sham',*group]])
        rows=[]
        for i,step in enumerate(grid):
            a=combined[:,i]
            check=diagnose(a,178885+k+i)
            s=(a[2]-a[3])/2
            shuffled=a[2]-a[4]
            def statistics(delta):
                x=delta[:,:2]
                return dict(mean=x.mean(0),absolute=x.abs().mean(0),count=(x.abs()>.02).sum(0),
                    correct=(x[:,0]>.02).sum(),greater=(x[:,0]>x[:,1].abs()).sum())
            rows.append(dict(step=step,check=check,reverse=statistics(s),shuffle=statistics(shuffled)))
        tests_out.append(dict(tag=tag,rows=rows))
    # No label IDs or prompts retained. Independent recomputation on 512 real paired contrasts.
    private={n:v[-1].float() for n,v in tape.items()}
    return dict(study='implant',eligible=eligible,n=512,absent_tokens=20*196608,assignment=digest(labels),
        direction=digest(P),visits=grid,start=start[0].mean(0),baseline=start[1],initial=start[2],
        means={a:z.mean(1) for a,z in tape.items()},energy=moves,checks=tests_out,choice=choice,physical=physical),private
