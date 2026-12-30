"""Direct logits, including an independently computed fixed-write model and a live sensitivity check."""
from grammar import *
from lastpos import Cache
used=t.zeros(len(nouns),device=gpu,dtype=t.bool)
used[sel]=True
nouns2=I([[w1(v),w1(v+'s')] for v in nouns])[~used]
x=I([[ids['The'],0,w1(p),w1('the'),w1(d)] for p in ('beside','behind') for d in ('tree','trees') for _ in range(2)]).repeat(len(nouns2),1,1)
x[:,:,1]=nouns2.repeat(1,4)
x=x.flatten(0,1)
sign=T([1.,-1.]).repeat(len(x)//2)
def evaluate(k,w):
    global end
    L=Cache(w,x,I([5]*len(x)))
    base={}
    q=L.live(save=base)[0]
    def signed(h):
        z=logits(w,h)
        return sign*(z[...,w1('is')]-z[...,w1('are')])
    clean=signed(L.h)
    results=[]
    for pick in [151,186,178,163]:
        layer,head=divmod(pick,12)
        def hook(i,a):
            if i==layer:a[:,:,head]=a[:,A(len(x))^1,head]
            return a
        def lock(i,a):
            return hook(i,base[i][0].clone())
        posts=t.stack([L.live(layer,head=fn)[0] for fn in (lock,hook)])
        results.append((clean-signed(posts)).view(2,-1,8).mean(2))
    c=t.stack(results,2)
    if k==29052:end=c
    b=ci((c-end).transpose(0,1),4)
    ref=T(src('reserved')['states'][str(k)]['costdiff'])
    error=agree(b[0],ref.double(),.0003)
    keep=(b[:,2,2]<-.02)&(b[:,3,1]>.02)
    return dict(error=error,frozen=b[0],live=b[1],direction=keep)
run(evaluate,dates=list(reversed(M['model_dates'])))
