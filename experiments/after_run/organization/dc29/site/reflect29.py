"""Exploratory final-port readout test. Pair-aware controls are disallowed for the original claim."""
from port29 import *
def run(item):
    rows=[]
    for k in item['models']:
        w=physical(k);O=axes(w);unit=lambda x:nn.normalize(x,dim=-1)
        for j in (1,2):
            for n in (2,3):
                ids=cycle(j)[:,:n]
                X,S=view(w,ids,12 if j==1 else 8,291350+10*j+n)
                base=margins(w,X,ids)
                eligible=(base*S>.02).all((1,2))
                gaps=[];sides=[];norms=[];tv=[];sp=[];err=[]
                for i in range(n):
                    own=O[ids[:,i]]
                    rest=O[ids[:,ar(n)!=i]]
                    def residual(r):
                        C=t.linalg.qr(r.mT,mode="reduced").Q
                        return own-(C@(C.mT@own[:,:,None])).squeeze(2)
                    dirs=unit(t.stack([own,residual(rest.roll(1,0)),residual(rest)]))
                    delta=-2*(X[None]*dirs[:,:,None]).sum(-1,True)*dirs[:,:,None]
                    Y=X[None]+delta
                    err.append((Y.norm(dim=3)-X.norm(dim=2)).abs().max())
                    g=t.stack([margins(w,y,ids) for y in Y])
                    gaps.append((-S[:,i]*g[:,:,:,i]).amin(2))
                    sides.append((g-base).abs()[:,:,:,ar(n)!=i].amax((2,3)))
                    norms.append(delta.norm(dim=3).mean((1,2)))
                    q=t.cat([X[None],Y]).flatten(1,2)
                    target=code()[ids[:,ar(n)!=i]].flip(2)[:,:,0]
                    target=code()[ids[:,ar(n)!=i]][:,None].expand(-1,len(S),-1,-1).gather(3,(S[:,ar(n)!=i]<0).long()[None,:,:,None].expand(len(ids),-1,-1,-1)).flatten(0,1)
                    vals=[]
                    for b in ar(q.size(1)).split(48):
                        z=norm(q[:,b],w["ln_f.weight"].double())
                        lp=(z@w['ff_out.weight'].double().T).log_softmax(-1)
                        d=(lp[1:]-lp[:1]).abs()
                        spare=d.gather(2,target[b,:,0].expand(3,-1,-1)).amax(2)
                        vals.append(t.stack([spare,(lp[1:].exp()-lp[:1].exp()).abs().sum(2)/2],2))
                    p=t.cat(vals,1)
                    sp.append(p[:,:,0].view(3,N,-1).amax(2));tv.append(p[:,:,1].mean(1))
                flip=t.stack(gaps).amin(0)>.02
                spill=t.stack(sides).amax(0)
                strict=t.stack(sp).amax(0)
                hit=eligible&flip&(spill<=.01)
                rows.append(dict(k=k,j=j,n=n,eligible=eligible.sum(),flip=(flip&eligible).sum(1),hit=hit.sum(1),
                    strict=(hit&(strict<=.0005)).sum(1),spill=spill.median(1).values,logp=strict.median(1).values,
                    dose=t.stack(norms).mean(0),tv=t.stack(tv).mean(0),maxnorm=t.stack(err).max()))
            print(k,j,tick(),flush=True)
    return dict(rows=rows,arms="blind shuffled protected")
