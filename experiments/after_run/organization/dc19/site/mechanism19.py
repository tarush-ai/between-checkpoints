"""Read-only local Jacobian, trajectory coding and fixed panel schedule fixtures."""
from bench18 import advance,tick
from diagnostic18 import material
from capture19 import share_prefix
import contextlib
import torch as t
import torch.nn.functional as F
import historical as h
from metrics18 import T,summary
from format19 import mask_data
D='cuda'

def gram(sample):
    # Exactly specified FP64 local residual reconstruction conditional on native BF16 inputs and adjoints.
    r,b,f,w,gain,eps=sample
    r=r.double().requires_grad_()
    b=b.double()
    w=w.double()
    up,gate=(f.double()*gain.double()).chunk(2,0)
    den=(r.square().mean(-1,True)+eps).rsqrt()
    u=(r*den)@up.T
    a=(r*den)@gate.T
    s=a.sigmoid()
    z=u*F.silu(a)
    y=r+z@w.T
    total=t.autograd.grad(y,r,b,retain_graph=True)[0]
    # two paths per unit through RMS, with full derivative of the RMS scale
    def rms(m):
        return den[:,None]*m[None]-den[:,None].pow(3)*r[:,None,:]*(r@m.T)[:,:,None]/r.size(-1)
    d1=rms(up)*F.silu(a)[:,:,None]
    d2=rms(gate)*(u*s*(1+a*(1-s)))[:,:,None]
    scale=b@w
    paths=(d1+d2)*scale[:,:,None]
    assert t.allclose(b+paths.sum(1),total,rtol=1e-8,atol=1e-11)
    dot=lambda x,y:(x*y).sum(-1)
    E=(scale/w.norm(dim=0)).square()
    K=dot(d1+d2,d1+d2)*w.norm(dim=0).square()
    U=E*K
    assert t.allclose(U,dot(paths,paths),rtol=1e-8,atol=1e-16)
    signed=2*dot(paths,total[:,None])-U
    reverse=[]
    for j in [0,3,7]:
        one=t.autograd.grad(z[:,j],r,scale[:,j],retain_graph=True)[0]
        reverse.append((one-paths[:,j]).abs().amax())
        reduced=z.clone()
        reduced[:,j]=0
        child=r+reduced@w.T
        post=t.autograd.grad(child,r,b,retain_graph=True)[0]
        assert t.allclose(signed[:,j],dot(total,total)-dot(post,post),rtol=1e-6,atol=1e-15)
        assert t.allclose(y-child,z[:,j,None]*w[:,j],rtol=1e-7,atol=1e-11)
    c=T([.0625,.125,.25,.5,2.,4.,8.,16.])
    assert t.allclose((z*c)@(w/c).T,y-r,atol=1e-11)
    assert t.allclose((scale/c)[:,:,None]*((d1+d2)*c[None,:,None]),paths,rtol=1e-9,atol=1e-15)
    proxy=E.mean(0)*K.mean(0)
    return t.stack([t.stack(reverse).max(),(U-dot(paths,paths)).abs().amax(),
        (signed<0).double().mean(),(dot(d1,d2)<0).double().mean(),
        (U.mean(0).argmax()!=proxy.argmax()).double(),(U.sum(0).argmax()!=signed.sum(0).argmax()).double()]).detach()

def coding(V,A):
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
    return dict(n=label.numel(),reversals=int(rev.sum()),cert_rev=int((rev&cert).sum()),abstain=int((~cert).sum()),
        raw_errors=int((lab(est)!=label).sum()),fp32_errors=int((lab(calc(g[1:-1].float().double()))!=label).sum()),
        after_fallback=int((t.where(cert,lab(est),label)!=label).sum()),encode_check_s=tick()-start,
        code_bytes=code.numel()+step.numel()*4,ring_bytes=V[1:-1].numel()*4)

def fixed(tr,panel):
    # Repeat the exact six forwards, comparing the same state under distinct schedules.
    import instrument,copy
    rows={}
    def run(name,obj,side):
        s=t.cuda.Stream() if side else t.cuda.current_stream()
        start=tick()
        s.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(s):
            marks=[]
            out=obj.acquire('P5',mark=lambda n:marks.append((n,t.cuda.Event(enable_timing=True))))
            done=t.cuda.Event();done.record()
        t.cuda.current_stream().wait_event(done)
        dt=tick()-start
        rows[name]=dt
        return out
    base=run('full',panel,False)
    with contextlib.ExitStack() as st:
        share_prefix(st,panel)
        for name,side in [('reuse',False),('side',True)]:instrument.compare(base,run(name,panel,side))
        # Immutable snapshot, no optimization allowed to mutate the live model.
        start=tick()
        from types import SimpleNamespace
        params=[(n,p.detach().clone()) for n,p in tr.model.named_parameters()]
        fake=SimpleNamespace(model=SimpleNamespace(named_parameters=lambda:iter(params)))
        old=panel.tr
        panel.tr=fake
        rows['copy']=tick()-start
        try:instrument.compare(base,run('snapshot',panel,True))
        finally:panel.tr=old
    return rows
def measure(s,cfg,meta):
    tr=s.tr
    valid=mask_data(h)
    gen=t.Generator(device=D).manual_seed(19311)
    idx=t.stack([t.randperm(int(v.sum()),device=D,generator=gen)[:32] for v in valid])
    idx=t.stack([v.nonzero().flatten()[i] for v,i in zip(valid,idx)])
    panel,replaced=material(tr)
    assert not replaced
    V=[];A=[];tests=[];times=[]
    for j in range(21):
        if j:
            k=cfg['parent']+j
            batch,pred=h.data(k)
            assert t.equal(tr.get_labels(batch)!=-100,pred[:,:-1])
            cache={}
            with contextlib.ExitStack() as st:
                if j in (1,10,20):
                    for layer in (0,7,15):
                        block=tr.model.transformer.blocks[layer]
                        def before(model,args,l=layer):cache['r',l]=args[0][0,:128].detach().clone()
                        def after(model,args,out,l=layer):
                            def grab(g):cache['b',l]=g[0,:128].detach().clone()
                            st.callback(out.register_hook(grab).remove)
                        st.callback(block.ff_norm.register_forward_pre_hook(before).remove)
                        st.callback(block.ff_out.register_forward_hook(after).remove)
                        cu=idx[layer,:8]
                        cache['p',layer]=[block.ff_proj.weight.detach()[t.cat([cu,cu+1536])],block.ff_out.weight.detach()[:,cu],
                            block.ff_norm.weight.detach().clone(),getattr(block.ff_norm,'eps',1e-5)]
                loss=advance(tr,batch)
                h.check.verify(tr,s.records[str(k)],batch,loss)
            if cache:
                for l in (0,7,15):tests.append(gram((cache['r',l],cache['b',l],*cache['p',l])))
        V.append(t.cat([block.ff_out.weight.detach().T[cu] for block,cu in zip(tr.model.transformer.blocks,idx)]))
        base=panel.forward()[0]['N']
        A.append(t.cat([base[:,l,cu] for l,cu in enumerate(idx)],1))
        if j in (0,10,20):times.append(fixed(tr,panel))
        if j%5==0:print('MECHANISM',j,flush=True)
    return dict(item=cfg,arm='mechanism',endpoint=h.ref.state(tr),gram=t.stack(tests).tolist(),
        code=coding(t.stack(V),t.stack(A)),schedule=times)
