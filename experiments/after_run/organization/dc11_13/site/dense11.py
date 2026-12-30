from tasks11 import *
from experiments.after_run.organization.dc_v1.learning import restore
import optimizer11
def frozen(tr):
    w={k.removeprefix("transformer."):v.detach().clone() for k,v in tr.model.named_parameters()}
    for k in ["wte.weight","ff_out.weight"]:w[k]=w[k][:50280]
    return w
def writer_score(d,plan):
    a=plan["a"]
    rel=[]
    chord=d.diff(dim=0).norm(dim=-1)
    radius=d.norm(dim=-1)
    assert ((chord-plan["edge"]).abs()<=chord*3e-7+1e-12).all()
    assert ((radius-plan["radius"]).abs()<=radius*3e-7+1e-12).all()
    for variant,m in enumerate(plan["forecast"]):
        u=d if not variant else d/radius[:,:,None]
        val=a if not variant else a*radius[:,None]
        def calc(u,val):
            P=((u[1:]+u[:-1])[:,None]*val.diff(dim=0)[...,None]*.5).sum(0)
            V=(u.diff(dim=0)[:,None]*(val[1:]+val[:-1])[...,None]*.5).sum(0)
            return P.square().sum(-1)-V.square().sum(-1),(P+V).square().sum(-1)
        truth,net=calc(u,val);direct,_=calc(u[[0,-1]],val[[0,-1]])
        # Keep the failed test. Separate radius quantization from arithmetic closure.
        r0,r1=plan["radius"][[0,-1]]
        x,y=a[[0,-1]]
        expected=((y-x)*(y*r1.square()-x*r0.square())+x*y*plan["chord"].square()).clamp_min(0)
        real=(d[-1]*y[...,None]-d[0]*x[...,None]).square().sum(-1)
        scale=(x.abs()*r0+y.abs()*r1).square()
        rounding=1e-11*scale+1e-19
        assert ((real-net).abs()<rounding).all()
        assert ((expected-m["net"]).abs()<rounding).all()
        dr=(plan["radius"][[0,-1]].square()-radius[[0,-1]].square()).abs()
        dc=(plan["chord"].square()-(d[-1]-d[0]).square().sum(1)).abs()
        upper=(y-x).abs()*(x.abs()*dr[0]+y.abs()*dr[1])+(x*y).abs()*dc
        assert ((net-m["net"]).abs()<=upper+2*rounding).all()
        original=~t.isclose(net,m["net"],rtol=2e-6,atol=1e-8)
        emit("RADIUS",dict(W=h.dates[0],polar=variant,failed=original.sum(),n=original.numel(),
              called=(original&(m["call"]!=0)).sum(),netError=(net-m["net"]).abs().max(),
              floatError=(expected-m["net"]).abs().max(),slack=upper.amax(),
              residual=(real-net).abs().max(),dr=dr.amax(),chord=dc.amax()))
        strong=(net.sqrt()>.1*t.stack([q[q>0].median() for q in net[:,:512].sqrt()])[:,None])&(truth.abs()>.1*net)&(direct.abs()>.1*net)
        hit=strong&(truth*direct<0)
        point=m["call"]
        called=point!=0
        pred=called&(point*m["direct"]<0)
        error=called&(~strong|(point*truth<=0))
        escaped=(m["mid"]-truth).abs()>m["width"]
        rel.append([t.stack([x[:,sl].sum(1) for x in (strong,hit,called,pred,hit&pred,pred&~hit,hit&~pred,~called,error,escaped)]) for sl in (slice(0,512),slice(512,None))])
    return rel
def allocation(x,u):
    def terms(y,v):
        a=(((v[1:]+v[:-1])*.5)*y.diff(dim=0)).sum((0,2))
        b=(((y[1:]+y[:-1])*.5)*v.diff(dim=0)).sum((0,2))
        return a,b
    a,b=terms(x,u)
    c,d=terms(x[[0,-1]],u[[0,-1]])
    delta=(x[-1]*u[-1]-x[0]*u[0]).sum(1)
    err=t.stack([(a+b-delta).abs(),(c+d-delta).abs()]).max()
    assert err<1e-9
    gap=a.abs()-b.abs();short=c.abs()-d.abs()
    strong=(gap.abs()>.02)&(short.abs()>.02)&(delta.abs()>.02)
    flip=strong&(gap*short<0)
    stable=delta.abs()<.005
    hidden=stable&(a*b<0)&(a.abs()>.02)&(b.abs()>.02)
    # Restrict one common interpolation using same-state margins.
    ref=(x*u).sum(-1)
    first=(x*u[:1]).sum(-1);last=(x*u[-1:]).sum(-1)
    slope=last-first
    z=(ref-first)/t.where(slope==0,1.,slope)
    errz=.004/slope.abs().clamp_min(1e-30)
    lower,upper=z-errz,z+errz
    possible=(upper>=0)&(lower<=1)&((slope!=0)|((ref-first).abs()<=.004))
    p=possible[1:-1].reshape(19,-1,4,2)
    low=lower[1:-1].reshape_as(p);high=upper[1:-1].reshape_as(p)
    jointly=p.all(2)&(low.amax(2)>high.amin(2))
    return dict(n=len(a),resolved=strong.sum(),flip=flip.sum(),representation=(strong&(gap>0)).sum(),stable=stable.sum(),opposite=hidden.sum(),
        closure=err,pairs=flip.reshape(-1,4,2).any(1).sum(),dist=quant(gap-short),common=jointly.sum(),individually=p.all(2).sum(),infeasible=(~p).sum()),t.stack([a,b,c,d,delta,flip.double()])
def series(u,w):
    u=u.clamp_min(1e-90).log()
    w=w.clamp_min(1e-90).log()
    cut=T(1.25).log()
    def events(y):return ((y-y[0]).abs()>=cut).long()*(y-y[0]).sign()
    def on(y):
        a=events(y)
        ok=(a[1:]==a[:-1])&(a[1:]!=0)
        return t.where(ok,ar(len(y)-1)[:,None],99).amin(0)
    def lead(v,q):
        b,f=on(v),on(q)
        ok=(b<99)&(f<99)
        return t.stack([(ok&(b<f)).sum(),(ok&(b>f)).sum(),(ok&(b==f)).sum(),(~ok).sum(),(b<99).sum(),(f<99).sum()])
    b=on(u)
    path=events(u)
    count=(b<99).sum()
    thin={}
    for stride in [2,5,10,20]:
        phases=[]
        for phase in range(stride):
            idx=ar(21)[phase::stride]
            z=path[idx]
            times=t.where(z!=0,idx[:,None],99).amin(0)
            ok=(b<99)&(times<99)
            native=path[b.clamp_max(20),ar(len(b))]
            pred=path[times.clamp_max(20),ar(len(b))]
            phases.append(t.stack([count,((b<99)&(times==99)).sum(),(ok&(times!=b)).sum(),(ok&(native!=pred)).sum(),((b==99)&(times<99)).sum()]))
        thin[stride]=t.stack(phases)
    quiet=(w-w[0]).abs().amax(0)<T(1.05).log()
    exitback=(u[-1]-u[0]).abs()<T(1.05).log()
    out=(u-u[0]).amin(0)<-cut
    # Positive log growth in the relative score with a falling numerator.
    def denom(y):
        z=y.diff(dim=0)
        rel=z-y.logsumexp(1).diff()[:,None]
        return t.stack([(rel>0).sum(),((rel>0)&(z<0)).sum(),(z==0).sum()])
    return dict(lead=lead(u,w),reverse=lead(u.flip(0),w.flip(0)),phase=lead(u.roll(7,0),w),pairs=thin,
        returns=(quiet&exitback&out).sum(),stable=quiet.sum(),denom=denom(u),ends=denom(u[[0,-1]]),
        amp=quant((u-u[0]).abs().amax(0)))
def fixed_suffix(w,z,snaps):
    from phenomena11 import factor
    l,j=7,439
    bg,vec,full,empty,valid=factor(w,z,l,j)
    if not snaps:snaps.append((bg,vec,valid))
    x,v,admit=snaps[0]
    def suffix(q):return clean.suffix(make(w),z,q,l+1)["logits"]
    anchor=suffix(x)
    a=anchor.double().log_softmax(1);b=empty.double().log_softmax(1)
    kl=(a.exp()*(a-b)).sum(1)
    drift=(a-b).gather(1,z["answers"]).abs().amax(1)
    ok=admit&valid&(kl<=.001)&(drift<=.02)
    terms=[]
    for donor in (v,vec):
        y=x.clone()
        y[ar(len(y)),z["score"]]+=donor
        logits=suffix(y)
        independently=ind.run(w,z["ids"],z["score"],z["answers"],16,12,boundary=y,start=l+1)[0]
        assert (independently["vocabulary"]-logits).abs().max()<5e-5
        terms.append(stats(anchor,z)[:,0]-stats(logits,z)[:,0])
    return t.stack([ok.double(),kl,drift,*terms,stats(empty,z)[:,0]-stats(full,z)[:,0]])

def run(s):
    k=h.dates[0]
    tr=s.tr
    y=prior("predict")[k]
    lex=h.doc("tokenizer")["model"]
    z=dual(lex,3,16)
    labels=z["answers"]
    assert (labels.sort(1).values.view(16,4,2,2).diff(dim=1)==0).all()
    import exits11
    ports=[]
    bridges=[];snaps=[];axes=[];amplitude=[]
    results=[];tracker=[];meters=[];positions=[];roles=[]
    for route in (0,1):
        h.ref.restore_parent(s)
        for j in range(21):
            tick()
            if j:
                batch,pred=h.data(k+j)
                if j==1 and route:
                    tap=h.taps.Taps(tr,pred,h.ref.Take(),lambda _:None)
                    try:tap.arm();loss=restore.advance(tr,batch)
                    finally:tap.close()
                    assert t.equal(t.cat(tap.ce),s.arch["CE"])
                else:loss=restore.advance(tr,batch)
                h.check.verify(tr,s.records[str(k+j)],batch,loss)
                if j==1:
                    assert h.ref.state(tr)==h.doc("reportgrid"+str(k))["state"]
                if j+k in h.dates:
                    snap,_=h.snapshot(j+k)
                    for n,p in tr.model.named_parameters():assert restore.bits(p,snap["model/"+n])
                    del snap
            if not route:continue
            w=frozen(tr)
            if j==0:
                old=w
                check(w,z)
            if j==1:
                opt,opacket=optimizer11.summarize(s,tap,old,w)
                del tap,old
            before=h.ref.rng(tr)
            c,score,f,logits=capture(w,z)
            assert h.ref.rng(tr)==before
            a=w["ff_out.weight"][labels].double()
            r=clean.normalize(f).double()
            gain=w["ln_f.weight"].double()
            results.append((r,a[:,0]-a[:,1],gain,score))
            tracker.append(t.cat([w[f"blocks.{i}.ff_out.weight"].T for i in range(16)])[y["index"]].double())
            def metrics(l):
                v=c[l];ii=visible()[l]
                # RMS signed write over the common prefix sites. Preserve polarity as a separate field.
                sv=v["s"][:,ii]*v["norm"][ii].sqrt()
                return t.stack([v["G"][:,ii].sum(0),sv.square().mean(0).sqrt(),sv.mean(0),v["B"][:,ii].sum(0)])
            if j in (0,10,20):bridges.append(fixed_suffix(w,z,snaps))
            from community11 import axes as get_axes
            acts=t.cat([c[l]["s"][:,visible()[l]] for l in (2,8)],1)
            amplitude.append(acts.square().mean(0).sqrt())
            axes.append(get_axes(acts).mean(0))
            ports.append(exits11.retain(c,w))
            meters.append(t.cat([metrics(l) for l in (2,8)],1))
            if j%5==0:print("DENSE",k+j,float(score[:,0].mean()),flush=True)
            del w,c,logits
        print("PARITY",route,k,h.ref.state(tr),flush=True)
    h.ref.restore_parent(s)
    r,u,g,score=map(t.stack,zip(*results))
    u0=r*g[:,None]
    a,base=allocation(u0,u)
    b,alt=allocation(r,u*g[:,None])
    delta=((u0*u).sum(-1)-score[:,:,1]).abs().max()
    assert delta<=.0002
    field=t.stack(meters)
    emit("EXITS",[k,exits11.exits(ports,field)])
    exp=series(field[:,0],field[:,1])
    writer=writer_score(t.stack(tracker),y)
    triple=t.stack(bridges)
    ok=triple[:,0].bool().all(0)
    def test(col):
        score=triple[:,col].abs()
        visible=score[[0,2]].amax(0)<.0002
        hit=visible&(score[1]>.0012)
        return t.stack([ok.sum(),(ok&visible).sum(),(ok&hit).sum(),hit.sum()])
    ax=t.stack(axes)
    # Test product contrasts relative to their own entering RMS.
    both=(ax[:,:2].abs()>.5*amplitude[0])
    synthetic=ax[:,:2].mean(0).abs()>.5*amplitude[0]
    emit("INNER",dict(W=k,fixed=test(3),moving=test(4),ordinary=test(5),
        two=both.all(1).any(0).sum(),joint=synthetic.all(0).sum(),averaged=(synthetic.all(0)&~both.all(1).any(0)).sum()))
    emit("OPT",opt)
    return dict(W=k,credit=a,gainReader=b,shift=delta,writer=writer,series=exp,
        accuracy=(score[:,:,1]>0).double().mean(1)),dict(field=field,score=score,base=base,alt=alt,opt=opacket,
        triple=triple,axes=ax,direction=t.stack(tracker),a=y["a"],index=y["index"],r=r,u=u,g=g)

