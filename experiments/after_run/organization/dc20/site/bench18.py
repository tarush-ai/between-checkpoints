"""Isolated calibration and immutable restart challenge."""
import os,contextlib,inspect
from omit20 import *
import guard20
from science20 import save
def model(tr):
    return {k.removeprefix('transformer.'):p.detach() for k,p in tr.model.named_parameters()}
def guard(i,a,g,m,ref):
    assert a.shape==g.shape==(48,2048,1536) and a.dtype==g.dtype==t.bfloat16
    u=m[:,None]&visible()[i]
    e,s,_,_=guard20.calc(a,g,pair=False)
    q,ex,r=guard20.decide(a,g,e,s,u)
    truth=-(a.double()*g.double()).sum(1)[u]
    assert truth.numel()>0 and ((e[u].double()-truth).abs()<=r[u]).all()
    med=truth.abs().median()
    peak=truth.abs().topk(96).indices
    def diff(z):
        x=z[u].double()
        return t.stack([(x.sign()!=truth.sign()).sum(),((x.abs()>med)!=(truth.abs()>med)).sum(),
           (~t.isin(x.abs().topk(96).indices,peak)).sum(),(x-truth).abs().amax()])
    return t.cat([T([len(truth),len(ex)]),diff(ref),diff(e),diff(q)])
def runstage(s):
    global output
    cfg=json.loads(os.environ['DC_ITEM'])
    k=cfg['parent'];tr=s.tr
    assert k==h.dates[0] and tr.cfg.global_train_batch_size==96 and cfg['debit']==(9 if cfg['arm']=='controls' else 0)
    assert h.sha(inspect.getsource(type(tr).get_labels).encode())==json.loads(Path('grant.json').read_bytes())['meta']['labels']
    seed=prior('predictor' if cfg['debit'] or k==26400 else 'vel')[str(k)]
    idx=seed['idx'];end=seed['ends']
    assert visible()[ar(16)[:,None],idx].all()
    def sample(w):return t.cat([params(w,l)[0].T[col] for l,col in enumerate(idx)])
    begin=tick()
    v=[sample(model(tr))]
    assert t.equal(v[0],end[0])
    events=[];audit=[]
    for j in range(1,21):
        b,m=h.data(k+j)
        assert t.equal(tr.get_labels(b)!=-100,m[:,:-1])
        with contextlib.ExitStack() as st:
            if j==1:
                count=[0]*16
                for layer,block in enumerate(tr.model.transformer.blocks):
                    def before(module,args,i=layer):
                        u=args[0]
                        mu=count[i];count[i]+=1
                        def inspect_grad(d):
                            sl=slice(48*mu,48*(mu+1))
                            with t.no_grad():audit.append(guard(i,u.detach(),d,m[sl,0],s.arch['E'][sl,i]))
                        st.callback(u.register_hook(inspect_grad).remove)
                    st.callback(block.ff_out.register_forward_pre_hook(before).remove)
            loss=restore.advance(tr,b)
            h.check.verify(tr,s.records[str(k+j)],b,loss)
        if j==1:
            assert len(audit)==32
            first=h.ref.state(tr)
        v.append(sample(model(tr)))
        if j==10:mid={n:p.clone() for n,p in model(tr).items()}
        events.append(tick()-begin)
        if j in (1,10,20):print('REPLAY',j,flush=True)
    assert t.equal(v[-1],end[1])
    snap,_=h.snapshot(k+20)
    assert all(restore.bits(p,snap['model/'+n]) for n,p in tr.model.named_parameters())
    del snap
    exact=h.ref.state(tr)
    h.ref.restore_parent(s)
    if cfg['arm']=='boundary':
        from boundary20 import verify
        check=verify(seed['A'],t.stack(v),seed)
        output=save(key,dict(parent=k,endpoint=exact,guard=t.stack(audit),boundary=check),None,tick()-begin)
        return
    challenge=writer(seed,t.stack(v),mid,k)
    print('CHALLENGE',challenge['cert_rev'],flush=True)
    if not cfg['debit']:
        output=save(key,dict(parent=k,first=first,endpoint=exact,guard=t.stack(audit),prefix=events,challenge=challenge),None,tick()-begin)
        return
    meta,raw=pilot(s,k,first)
    h.ref.restore_parent(s)
    output=save(key,dict(parent=k,first=first,endpoint=exact,guard=t.stack(audit),prefix=events,
        challenge=challenge,trial=meta),dict(delta=raw),tick()-begin)
def writer(seed,V,mid,k):
    A=seed['A']
    v=V.double();a=A.double()
    u,w=v[0],v[-1]
    n=w*a[-1,:,:,None]-u*a[0,:,:,None]
    S=t.zeros_like(n);W=t.zeros_like(n)
    for j in range(20):
        S+=.5*(a[j+1]-a[j])[:,:,None]*(v[j+1]+v[j])
        W+=.5*(a[j+1]+a[j])[:,:,None]*(v[j+1]-v[j])
    assert (S+W-n).abs().max()<1e-9
    literal=(S.square()-W.square()).sum(-1)
    tau=.1*n.square().sum(-1)+1e-10
    lab=lambda z:z.sign()*(z.abs()>tau)
    label=lab(literal)
    coarse=lab((((a[-1]-a[0])[:,:,None]*(w+u)-n)*n).sum(-1))
    rev=label*coarse<0
    start=tick()
    g=t.stack([(u*v).sum(-1),(w*v).sum(-1)],1)
    chord=g[0]+t.arange(21,device=D,dtype=t.float64)[:,None,None]*(g[-1]-g[0])/20
    delta=g[1:-1]-chord[1:-1]
    m=t.stack([delta.mean(1),(delta[:,1]-delta[:,0])/2],1)
    scl=m.abs().amax(0)
    step=t.nextafter(scl.float(),t.full_like(scl.float(),t.inf)).double().clamp_min(1e-40)/127
    code=(m/step).round().to(t.int8)
    decoded=code.double()*step
    z=chord[1:-1]+t.stack([decoded[:,0]-decoded[:,1],decoded[:,0]+decoded[:,1]],1)
    c=a[2:]-a[:-2]
    coeff=t.stack([-a[0]*c,a[-1]*c],1)
    const=(a[1]-a[0])*(g[0,1]*a[-1]-g[0,0]*a[0])+(a[-1]-a[-2])*(g[-1,1]*a[-1]-g[-1,0]*a[0])-n.square().sum(-1)
    calc=lambda p:(coeff*p[:,:,None]).sum((0,1))+const
    exact=calc(g[1:-1])
    assert (literal-exact).abs().amax()<1e-8
    est=calc(z)
    radius=(c.abs()*((a[-1]-a[0]).abs()*step[0]+(a[-1]+a[0]).abs()*step[1])).sum(0)*.50000001+1e-10*(1+const.abs())
    assert ((literal-est).abs()<=radius).all()
    cert=(est.abs()>tau+radius)|(est.abs()+radius<tau)
    assert t.equal(lab(est)[cert],label[cert])
    guess=seed['prediction']
    assert t.equal(seed['coarse'],coarse)
    alt=guess*coarse<0
    # midpoint piecewise linear approximation with actual midpoint
    piece=t.cat([t.lerp(u,v[10],ar(10)[:,None,None].double()/10),t.lerp(v[10],w,ar(11)[:,None,None].double()/10)])
    mscore=lab(calc(t.stack([(u*piece).sum(-1),(w*piece).sum(-1)],1)[1:-1]))
    schedules=[]
    for stride in [1,2,5,10,20]:
        c1=a[::stride]
        q=.5*(c1[1:]+c1[:-1])
        ctr=(q.mean(0)[:,:,None]*(w-u))
        approximation=lab((n*(n-2*ctr)).sum(-1))
        mask=approximation*coarse<0
        sampled=(q[:,:,:,None]*v[::stride].diff(dim=0)[:,None]).sum(0)
        full=lab((n*(n-2*sampled)).sum(-1))
        schedules.append(t.stack([mask.sum(),(mask&rev).sum(),(approximation!=label).sum(),(full!=label).sum(),(full*coarse<0).sum()]))
    B=copybank(204500+k,64);x=B['x'][:64]
    y=t.stack([B['target'],B['foil']],1)
    model0=mid
    z=End(model0,x)
    effects=[];matched=[];noop=[]
    offset=seed['idx'].size(1)
    for l,ix in enumerate(seed['idx']):
        xx=z.prod[l][:,ix]
        a0=z.post[l]+nn.linear(z.prod[l],params(model0,l)[0])
        vv=V[:,l*offset:(l+1)*offset]
        shifts=t.einsum('bj,ujd->ubd',xx,vv[[0,20]]-vv[10])
        vals=rawscore(model0,z.suffix(l,a0+shifts),y.expand(2,-1,-1))[:,:,0]
        effects.append(vals[1]-vals[0])
        sizes=shifts.norm(dim=-1,keepdim=True)
        same=shifts/sizes.clamp_min(1e-20)*sizes.amin(0)
        score=rawscore(model0,z.suffix(l,a0+same),y.expand(2,-1,-1))[:,:,0]
        matched.append(score[1]-score[0])
        noop.append((rawscore(model0,z.suffix(l,a0),y)-rawscore(model0,z.clean,y)).abs().max())
    return dict(noop=t.stack(noop).max(),matched=t.stack(matched).mean(1),schedules=t.stack(schedules),pred=alt.sum(),true_pos=(alt&rev).sum(),mid_errors=(mscore!=label).sum(),errors=(guess!=label).sum(),
        endpoint_errors=(coarse!=label).sum(),delta=t.stack(effects).mean(1),helpful=(t.stack(effects)>0).sum(1),n=label.numel(),reversals=int(rev.sum()),cert_rev=int((rev&cert).sum()),abstain=int((~cert).sum()),
        raw_errors=int((lab(est)!=label).sum()),fp32_errors=int((lab(calc(g[1:-1].float().double()))!=label).sum()),
        after_fallback=int((t.where(cert,lab(est),label)!=label).sum()),encode_check_s=tick()-start,
        code_bytes=code.numel()+step.numel()*4,ring_bytes=V[1:-1].numel()*4)
def pilot(s,k,first):
    tr=s.tr
    start=tick()
    pick=prior('support')[str(k+1)]
    i,j,p=[pick[tag].flatten() for tag in ('i','j','hom')]
    assert len(i)==2
    b,m=h.data(k+1);u,f=h.data(k+2)
    x,y=b['input_ids'],u['input_ids']
    def tokens(d):return d//2044,d%2044+3
    def target(x,i):
        row,pos=tokens(i)
        return x[row,pos+1]
    t0=target(x,i)
    assert t0[0]==t0[1] and t.equal(t0,target(y,j)) and t.equal(t0,target(y,p))
    same=t.zeros_like(m)
    same[:,:2047]=x[:,1:]==t0[0]
    mask=m.clone();mask[i//2044]=False
    def decoy(use):
        candidates=(mask&use).nonzero()
        dist=(s.arch['CE'][candidates[:,0],candidates[:,1]].double()-pick['loss'].mean()).abs()
        r,q=candidates[dist.argmin()]
        out=t.zeros_like(m)
        out[r,q]=True
        return out
    probes=t.cat([x[i//2044],y[j//2044],y[p//2044]])
    pos=t.cat([tokens(d)[1] for d in (i,j,p)])
    samey=probes[:,1:]==t0[0]
    other=~samey
    samey[ar(6),pos]=False
    a=t.zeros_like(m);b=t.zeros_like(m)
    a[tokens(i)[0][0],tokens(i)[1][0]]=True
    b[tokens(i)[0][1],tokens(i)[1][1]]=True
    z=t.zeros_like(a)
    arms=[z,z,a,b,a|b,decoy(same),decoy(~same),a,b]
    order=[0]+(1+at(8,203344+k)).tolist()
    responses={};metrics={};eps=[]
    parent=s.parent
    for no in order:
        h.ref.restore_parent(s)
        assert h.ref.state(tr)==parent
        v,m=h.data(k+1)
        print('DEBIT',no,flush=True)
        loss,ce,clips,grad,tap=intervention(tr,v,m,arms[no],False,baseclip if no>=7 else None)
        assert restore.bits(ce,s.arch['CE'])
        if no<2:
            h.check.verify(tr,s.records[str(k+1)],v,loss)
            assert h.ref.state(tr)==first
        ws=list(model(tr).values())
        if no==0:
            baseclip=clips[1];basegrad=grad;ref=[q.clone() for q in ws]
        diff=lambda x,y:t.stack([(a.double()-b).square().sum() for a,b in zip(x,y)]).sum().sqrt()
        metrics[no]=t.cat([clips,diff(grad,basegrad)[None],diff(ws,ref)[None],tap.sum(0)])
        rng=h.ref.rng(tr)
        scores,err=paired(model(tr),probes)
        assert rng==h.ref.rng(tr)
        responses[no]=scores
        eps.append(err)
        del grad
    raw=t.stack([responses[n]-responses[0] for n in range(9)])
    assert not raw[1].any()
    sel=raw[:,ar(6),pos].view(9,3,2)
    d=sel[2]-sel[3]
    return dict(order=order,meta=t.stack([metrics[n] for n in range(9)]),
         scores=sel,reciprocal=.5*(d[:,0]-d[:,1]),synergy=sel[4]-sel[2]-sel[3],
         fpmax=t.stack(eps).max(),same_n=samey.sum(),spill=raw[:,samey].mean(1) if samey.any() else None,
         other=raw[:,other].mean(1),other_abs=raw[:,other].abs().mean(1),elapsed=tick()-start),raw
