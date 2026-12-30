from engine30 import *
from historical import restore
def paired(w,x):
    result=[];epsilon=[]
    for block in x.split(4):
        states,cache=passnet(w,block,grad=False)
        del cache
        typ=states[:,:-1].reshape(-1,384)
        y=block[:,1:].reshape(-1)
        first=[];second=[]
        for ix in ar(len(y)).split(1024):
            logits=nn.linear(typ[ix],w["ff_out.weight"])
            first.append(nn.cross_entropy(logits,y[ix],reduction="none"))
            z=logits.double()
            second.append(z.logsumexp(1)-z.gather(1,y[ix,None]).flatten())
        v=t.cat(second)
        result.append(v.view(len(block),2047))
        epsilon.append((t.cat(first).double()-v).abs().max())
    return t.cat(result),t.stack(epsilon).max()
def intervention(tr,b,mask,remove,rescale,fixed,matchdelta=None):
    if remove.dtype==t.bool:
        assert not (remove&~mask).any()
    else:
        assert stage=='diffuse' and not rescale and fixed is None
        assert (remove>=0).all() and (remove<=mask.double()).all()
    # Exact loss function, unchanged logits. Change only derivative of fused terms.
    fn=tr.loss_fn
    cell=dict(zip(fn.__code__.co_freevars,fn.__closure__))['cross_entropy_loss']
    ce0=cell.cell_contents
    clip=tr.optim.clip_grads_and_collect_metrics
    ps=list(restore.parameters(tr).values())
    all_ce=[];weights=[];raw=[];summary=[]
    def ce(*a,**kw):
        result=ce0(*a,**kw)
        v=result[0]
        assert v.shape.numel()==48*2047
        n=len(all_ce)*48
        all_ce.append(v.detach().clone().view(48,2047))
        m=remove[n:n+48,:-1].reshape_as(v)
        def hook(dv):
            if m.dtype==t.bool:
                dw=dv.masked_fill(m,0)
            else:
                dw=dv*(1.-m).to(dv.dtype)
                assert t.equal(dw[m==0],dv[m==0]) and (dw[m==1]==0).all()
            if rescale:dw=dw*(196608./(196608.-remove.double().sum()))
            weights.append(t.stack([dv.double().sum(),dw.double().sum(),m.sum()]))
            return dw
        v.register_hook(hook)
        return result
    def measure(*a,**kw):
        if matchdelta is not None:
            assert stage=='diffuse' and fixed is None and not rescale
            ref,small,large=matchdelta
            observed=t.stack([(p.grad.double()-g.double()).square().sum() for p,g in zip(ps,ref)]).sum().sqrt()
            assert len(ps)==len(ref) and (observed/large-1).abs()<1.e-8 and 0<small<=large
            # Normalize the actual pre-clip difference vector after native backward.
            with t.no_grad():
                for p,g in zip(ps,ref):
                    p.grad.copy_(g.double()+(small/observed)*(p.grad.double()-g.double()))
        raw.extend([p.grad.clone() for p in ps])
        r=clip(*a,**kw)
        norm0=r["total_grad_norm"].detach().cuda().reshape(())
        c=(1/(norm0+1e-6)).clamp(max=1)
        for v,p in zip(raw,ps):
            assert restore.bits(v*c,p.grad)
            if fixed is not None:p.grad.copy_(v*fixed)
        summary.extend([norm0,c,c if fixed is None else fixed])
        return r
    cell.cell_contents=ce
    tr.optim.clip_grads_and_collect_metrics=measure
    try:loss=restore.advance(tr,b)
    finally:
        cell.cell_contents=ce0
        tr.optim.clip_grads_and_collect_metrics=clip
    assert len(raw)==99 and len(weights)==len(all_ce)==2
    return loss,t.cat(all_ce),t.stack(summary),raw,t.stack(weights)
