"""M004. Transfer the three Ai2 frozen bank addresses. Fit on discovery topics only."""
from tokens import *
from lastpos import Cache
cases=src('cases')
texts=[p.format(word)+' bank' for j,pair in enumerate(cases['topics']) for p in
    (['I read about {} and the','We discussed {} near the','They mentioned {} at the'] if j<16 else
    ['The report mentioned {} and the','She described {} close to the','We heard about {} by the']) for word in pair]
x,n=encode(texts)
m=96
def norm(z):
    idf=((m+1)/(1+(z[:m]>0).sum(0))).log()
    return unit(z*idf)
def cluster(z):
    q=z[:m]
    a=q-q.mean(0)
    y=t.linalg.eigh(a@a.T).eigenvectors[:,-1]>0
    for _ in range(15):
        cent=unit(t.stack([q[~y].mean(0),q[y].mean(0)]).nan_to_num())
        y=(q@cent.T).argmax(1).bool()
    truth=A(len(y))%2
    if (y==truth).float().mean()<.5:y=~y
    return y
def score(z,y):
    a=z[:m];b=z[m:]
    ref=unit(t.stack([a[~y].mean(0),a[y].mean(0)]).nan_to_num())
    pred=b@ref.T;truth=A(len(b))%2
    good=pred[A(len(b)),truth]
    v=t.stack([(pred.argmax(1)==truth).float(),good-b@unit(a.mean(0)),good-pred[A(len(b)),1-truth]],1)
    return ci(v.view(-1,6,3).mean(1),3.25)
def measure(k,w):
    L=Cache(w,x,n)
    h=[q[0] for q in L.history]+[L.h]
    scale=[];lanes=[];pr=[]
    for i in range(16):
        a=h[i+1]-F.linear(L.z[:,i],W(w,i,'ff_out'))
        scale.append(t.rsqrt(a.square().mean(1,True)+1e-6))
        pr.append(W(w,i,'ff_proj')*W(w,i,'ff_norm'))
        lanes.append(F.linear(a*scale[-1],pr[-1]).chunk(2,1))
    out={}
    def keep(z,b):
        v,j=z.topk(b,1)
        return norm(t.zeros_like(z).scatter_(1,j,v))
    for _,i,u,_,sg in cases['chosen']:
        if not mask[i,u]:continue
        a=[];b=[]
        for j in range(i):
            mat=(pr[i]@W(w,j,'ff_out')).view(2,1536,1536)
            for r in range(2):
                prod=L.z[:,j]*mask[j]*scale[i]
                val=prod*mat[r,u]*lanes[i][r][:,u,None].sign()
                mu=prod.abs()*mat[r,mask[i]].abs().mean(0)
                a.extend([(val-mu).relu(),(-val-mu).relu()])
        for j in range(i+1,16):
            du,dg=(pr[j]@W(w,i,'ff_out')[:,u]).chunk(2)
            up,g=lanes[j]
            b.append(((du*F.silu(g)+dg*up*g.sigmoid()*(1+g*(1-g.sigmoid())))*scale[j]*mask[j]*L.z[:,i,u,None]).abs())
        def edit(j,p):
            if i==j:
                p=p.clone();p[:,u]=0
            return p
        changed=L.run(edit=edit,start=i)[1]
        c=norm(((t.stack(changed[1:],1)-L.z[:,i+1:])*mask[i+1:]).abs().flatten(1))
        z=keep(t.cat(a,1),800);r=keep(t.cat(b,1),1000)
        labels=cluster(z)
        out[str(i)]=dict(score=t.stack([score(f,labels) for f in (z,r,c)]),same=(sg*L.z[m:,i,u]>0).float().mean(),
            train=(labels==A(m)%2).float().mean())
    return out
run(measure)
