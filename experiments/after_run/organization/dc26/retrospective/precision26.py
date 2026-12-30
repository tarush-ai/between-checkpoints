"""Post hoc numerical sensitivity. Do not replace originally adjudicated visits."""
from retro26 import *
def measure(c,l,u,a,b):
    W=params(c.w,l)[0]
    fac=c.prod[l]
    with t.enable_grad():
        v=c.before[l+1].detach().requires_grad_(True)
        y=c.suffix(l,v)
        g,=t.autograd.grad(margin(c,a,b,y).sum(),v)
    grad=g@W[:,u]
    value=grad*fac[:,u]
    matched=fac[:,u[0]].abs()*W[:,u[0]].norm()/W[:,u[1]].norm()*fac[:,u[1]].sign()
    normed=grad[:,1]*matched
    val=pair(value);base=margin(c,a,b,c.clean)
    approx=t.stack([val[:,0],val[:,0]-val[:,1],val[:,0]-val[:,2],value[:256,0],value[256:,0],
        base[:256],base[256:],val[:,0]-pair(normed)],1)
    return approx,deletion(c,l,u,a,b)
def run(item):
    panels=[prompts(i) for i in (17,18)]
    rows=[];diff=[];calls=[];truth=[]
    for day in item['models']:
        w={name:p.double() for name,p in physical(day).items()}
        batches=[(End(w,x),End(w,s),a,b) for x,s,a,b in panels]
        for l,u,r,k,sg in challenge:
            ids=T([u,r,k],I)%1536
            assert visible()[l,ids].all()
            hits=[]
            for part,(c,sh,a,b) in enumerate(batches,17):
                raw=measure(c,l,ids,a,b);bad=measure(sh,l,ids,a,b)
                pred,reference=[criterion(v,d,sg) for v,d in zip(raw,bad)]
                hits.append(t.stack([reference['clean'],pred['passed'],reference['passed']]))
                rows.append(dict(day=day,address=u,part=part,derivative=pred,direct=reference))
                diff.append(t.stack([(raw[0][:,0]-raw[1][:,0]).abs().mean(),(bad[0][:,0]-bad[1][:,0]).abs().mean()]))
            calls.append(t.stack(hits).all(0))
        del batches,w
        print('double',day,flush=True)
    ab=t.stack(calls).view(len(item['models']),3,3)
    return dict(rows=rows,decisions=ab,errors=t.stack(diff).mean(0),
        TP=(ab[...,1]&ab[...,2]).sum(0),FP=(ab[...,1]&~ab[...,2]).sum(0),FN=(~ab[...,1]&ab[...,2]).sum(0),
        eligible=ab[...,0].sum(0))
