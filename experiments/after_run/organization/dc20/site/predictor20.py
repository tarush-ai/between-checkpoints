from fast17 import *
def run(item):
    private={};out=[]
    for k in item['models'][::2]:
        idx=t.stack([slots(l,96) for l in range(16)])
        def cols(w):return t.cat([params(w,l)[0].T[js] for l,js in enumerate(idx)])
        u=cols(physical(k));v=cols(physical(k+20))
        a=t.stack([obs(k+i)('N').flatten(1)[:,(ar(16)[:,None]*1536+idx).flatten()] for i in range(21)])
        # Constant writer velocity, actual signed response path. Estimate effect of endpoint substitution on a separate fresh use at t=10.
        b=a.double()
        dv=v.double()-u.double()
        n=v.double()*b[-1,:,:,None]-u.double()*b[0,:,:,None]
        tau=.1*n.square().sum(-1)+1e-10
        def score(bm):
            wr=dv*bm[...,None]
            s=n-wr
            e=(s.square()-wr.square()).sum(-1)
            return e.sign()*(e.abs()>tau)
        ordinary=score((b[0]+b[-1])*.5)
        guess=score(.5*(b[1:]+b[:-1]).mean(0))
        mask=guess*ordinary<0
        private[str(k)]=dict(idx=idx,A=a,ends=t.stack((u,v)),prediction=guess,coarse=ordinary)
        out.append(dict(k=k,n=guess.numel(),predict=mask.sum(),substitution='late'))
    return dict(calls=out),private
