"""Post-audit sign challenge. Reacquire the original operands by unchanged replay."""
import torch as t
import contextlib
from bench18 import advance,tick
from guard19 import calc,decide
from format19 import mask_data
from metrics18 import T
import historical as h
D='cuda'
def measure(s,cfg,meta):
    tr=s.tr
    mask=mask_data(h)
    assert cfg['parent']==14400 and cfg['steps']==20
    results=[];checks=[];stepwise=[];cases=[]
    elapsed=[];energy=[]
    start=tick()
    for j in range(1,21):
        k=14400+j
        b,pred=h.data(k)
        assert t.equal(tr.get_labels(b)!=-100,pred[:,:-1])
        seen=set()
        calls=[0]*16
        amps={};signs=[]
        with contextlib.ExitStack() as st:
            def hook(layer,out):
                a=out.detach()
                mu=calls[layer]
                calls[layer]+=1
                assert a.shape==(48,2048,1536) and mu<2
                use=mask[layer][None]&pred[mu*48:mu*48+48,:1]
                @t.no_grad()
                def audit(g):
                    assert (mu,layer) not in seen
                    seen.add((mu,layer))
                    assert g.dtype==a.dtype==t.bfloat16
                    fast,m,_,_=calc(a,g,pair=False)
                    y,exc,r=decide(a,g,fast,m,use)
                    old=-(a.float()*g.float()).sum(1)
                    valid=old[use]
                    candidate=y[use]
                    z=fast[use]
                    # Bound the FP64 reference separately. No classification of
                    # exact zero as correct solely because two rounded sums agree.
                    product=a.double()*g.double()
                    ref=-product.sum(1)[use]
                    scale=product.abs().sum(1)[use]
                    certain=ref.abs()>scale*2.30e-13
                    assert ref.isfinite().all() and ((ref-z.double()).abs()<=r[use]).all()
                    mark=t.zeros_like(use)
                    mark.flatten()[exc[:,0].long()]=True
                    flagged=mark[use]
                    assert t.equal(candidate[~flagged],z[~flagged])
                    def score(x):
                        wrong=certain&(x.sign()!=ref.sign())
                        return t.stack([wrong.sum(),(wrong&(x==0)).sum(),(wrong&~flagged).sum(),
                                (wrong&(x!=0)).sum(),(x.sign()!=ref.sign()).sum()])
                    scores=t.stack([score(x) for x in (valid,z,candidate,candidate.bfloat16())])
                    assert not scores[1,2]
                    diff=valid.sign()!=candidate.sign()
                    signs.append(diff.sum())
                    checks.append(t.stack([use.sum(),flagged.sum(),certain.sum(),(~certain&(scale==0)).sum(),
                            (diff&flagged).sum(),(diff&certain).sum(),(valid.view(t.int32)!=candidate.view(t.int32)).sum()]))
                    if diff.any():
                        ids=(use&(old.sign()!=y.sign())).nonzero()
                        # An alternative FP64 reduction order and enclosure.
                        q=product[ids[:,0],:,ids[:,1]]
                        alternate=-q.flip(1).sum(1)
                        assert t.equal(alternate.sign(),ref[diff].sign())
                        cases.append(dict(step=k,n=len(ids),legacy_error=int((valid[diff].sign()!=ref[diff].sign()).sum()),
                            fast_error=int((z[diff].sign()!=ref[diff].sign()).sum()),guard_error=int((candidate[diff].sign()!=ref[diff].sign()).sum()),
                            abs64_max=float(ref[diff].abs().max()),relative64_min=float((ref[diff].abs()/scale[diff]).min()),
                            reverse_order_max=float((alternate-ref[diff]).abs().max())))
                    results.append(scores)
                    amps[mu,layer]=t.stack([x.double().abs().mean(0) for x in
                       (old[:,mask[layer]],fast[:,mask[layer]],y[:,mask[layer]],y[:,mask[layer]].bfloat16(),-product.sum(1)[:,mask[layer]])])
                st.callback(out.register_hook(audit).remove)
            for l,block in enumerate(tr.model.transformer.blocks):
                st.callback(block.act.register_forward_hook(lambda _,args,out,l=l:hook(l,out)).remove)
            loss=advance(tr,b)
        h.check.verify(tr,s.records[str(k)],b,loss)
        assert len(seen)==32
        counts=t.stack(signs).sum()
        stepwise.append(counts)
        energy.append(t.cat([.5*(amps[0,l]+amps[1,l]) for l in range(16)],1))
        elapsed.append(tick()-start)
        print('ENVELOPE',k,flush=True)
    v=t.stack(energy)
    first=lambda a:(a>=.8*v[:,4:5].amax(0)).int().argmax(0)
    hit=first(v)
    reached=(v>=.8*v[:,4:5].amax(0)).any(0)
    rank=v.topk(64,dim=-1).indices
    loss=t.stack([(~(rank[:,i,:,None]==rank[:,4,None,:]).any(-1)).sum() for i in range(4)])
    total=t.stack(checks).sum(0)
    observed=t.stack(stepwise)
    expected=T(cfg['mismatch'])
    assert t.equal(observed.double(),expected)
    return dict(arm='challenge',item=cfg,endpoint=h.ref.state(tr),score=t.stack(results).sum(0).tolist(),
        checks=total.tolist(),observed=observed.tolist(),cases=cases,elapsed_s=elapsed,
        onset=((hit[:4]!=hit[4])|~reached[:4]).sum(1).tolist(),top_misses=loss.tolist())
