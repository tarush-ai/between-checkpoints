from reveal25 import original
from engine25 import *
@t.enable_grad()
def micro(w,ids,valid,sample,position):
    z,a=passnet(w,ids)
    dy=t.zeros_like(z)
    cost=[]
    for j in range(len(ids)):
        q=z[j,:-1].detach().requires_grad_()
        loss=nn.cross_entropy(nn.linear(q,w['ff_out.weight']),ids[j,1:],reduction='none')*valid[j]
        cost.append(loss.detach())
        dy[j,:-1]=t.autograd.grad(loss.sum()/(96*2047),q)[0]
    grads=t.autograd.grad(z,[part[2] for part in a.values()],dy)
    with t.no_grad():
        energy=t.zeros(len(ids),2047,device=D,dtype=F)
        f=[];e=[];mx=[]
        for l,g in enumerate(grads):
            i=sample[l]
            p=a[l][2].detach()[:,:-1,i]
            effect=-p.double()*g[:,:-1,i].double()
            energy+=effect.abs().sum(-1)
            e.append(effect.sum(1))
            f.append(p[ar(len(ids)),position.clamp_min(0)])
            mx.append(p.abs().amax(1))
    return t.stack(cost),energy,t.cat(e,1),t.cat(f,1),t.cat(mx,1)
def study(k,y,ce):
    width=y.size(1)
    ranking=y.argsort(dim=1,stable=True).argsort(1)
    quiet=ranking<width//2
    high=ranking>=width-21
    uniform=t.ones_like(y)/width
    losses=ce.double().clamp_min(1e-6)
    error=losses/losses.sum(1,True)
    oracle=high.double()/21
    mixed=(uniform+error+oracle)/3
    estimates=[]
    g=gen(257001+k)
    for design,pi in zip(['uniform','loss','tail','mixed'],[uniform,error,oracle,mixed]):
        pick=t.multinomial(pi,2000,replacement=True,generator=g)
        for group,take in zip(['quiet','all','tail'],[quiet,quiet|~quiet,high]):
            truth=y*take
            true=truth.sum()
            expectation=(truth*(pi>0)).sum(1)
            weighted=truth/pi.clamp_min(1e-30)*(pi>0)
            variance=(((weighted-expectation[:,None])**2)*pi).sum()
            bias=expectation.sum()-true
            obs=weighted.gather(1,pick).sum(0)
            mse=(obs-true).square().mean()
            assert true>0 and (obs.mean()-expectation.sum()).abs()<7*(variance/2000).sqrt()+1e-10
            estimates.append(dict(k=k,n=len(y),design=design,group=group,support=bool((pi[take]>0).all()),truth=true,relbias=bias/true,
                relmse=(variance+bias**2)/true**2,empirical=mse/true**2,covered=((obs-true).abs()<=1.96*variance.sqrt()).sum(),draws=len(obs),
                contact=take.gather(1,pick).any(0).sum(),avg_hits=take.gather(1,pick).double().sum(0).mean()))
    return estimates
def run(item):
    sample=prior('admit')['sample'];idx=(sample+ar(16)[:,None]*1536).flatten()
    assert visible().flatten()[idx].all()
    records=[];stats=[]
    for k in item['batches']:
        ids,g,m,pos=original(k);w=weights(k-1)
        packets=[micro(w,ids[i],m[i],sample,pos[i]) for i in ar(96).split(8)]
        ce,y,e,f,mx=[t.cat(values)[m] for values in zip(*packets)]
        assert ce.isfinite().all() and y.isfinite().all()
        ref_ce=g('CE')[m]
        ref_f=g('F').flatten(1)[m][:,idx]
        ref_e=g('E').flatten(1)[m][:,idx]
        def err(a,b):
            d=(a.double()-b.double())
            return t.stack([(d!=0).sum(),d.abs().max(),d.norm()/b.double().norm(),corr(a.double().flatten(),b.double().flatten())])
        stats.extend(study(k,y,ref_ce))
        records.append(dict(step=k,n=m.sum(),ce=err(ce,ref_ce),sample=err(f,ref_f),signed_E=err(e,ref_e),max_ratio=quant(mx/f.abs().clamp_min(1e-8))))
        print(k,pack(records[-1]),flush=True)
    return dict(details=stats,audit=records)
