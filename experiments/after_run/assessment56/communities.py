from tokens import *
from lastpos import Cache
url=arr('fresh').long()[1536:1664,:16].clone()
tailid=encode([' http://www'])[0]
url[:,-tailid.size(1):]=tailid
def eligible(g):
    v=I(g)
    return v[mask.flatten()[v]]
g=src('group')
sets=[eligible(v) for v in [[1536*i+u for i,u in g['units']]]+g['controls']]
hubs=eligible(src('graph')['hubs'])
vocab={v:i for i,v in enumerate(src('vocab'))}
article=arr('article').long()[1344:1472,:16].repeat(2,1)
article[:128,-1]=vocab[' an'];article[128:,-1]=vocab[' a']
old,ctrl,words=src('sound')
sounds=[eligible(r) for r in [old,[4*1536+64,12*1536+720]]+ctrl]
labels=[I([vocab[' '+s] for s in group]) for group in words]
pairs=src('pairs')
x,n=encode([f'{a}/{b}=' for row in pairs for a,b,v in row])
target=I([vocab[str(v)] for row in pairs for a,b,v in row])
divisor=I(pairs)[:,:,1]
chosen=eligible(src('lock')['choice'][2])
def urls(w):
    l=Cache(w,url,I([16]*128))
    err=l.check()
    with t.enable_grad():
        h,z=l.run(grad=True)
        scores=t.autograd.grad(logits(w,h).log_softmax(1).amax(1).sum(),z[:14])
        val=t.stack([a*b.detach() for a,b in zip(scores,z)],1)
        rank=val.masked_fill(~mask[:14],-t.inf).topk(5,-1).indices+A(14)[None,:,None]*1536
    hit=t.isin(rank,sets[0]).any((1,2))
    gates=mask.flatten().repeat(9,1)
    gates[4:]=False
    gates[4:,hubs]=True
    for j,r in enumerate(sets):
        gates[j,r]=False
        gates[4+j,r]=True
    # Leave every unexamined coordinate at its natural value.
    gates[:,~mask.flatten()]=True
    def edit(i,p):
        return p*gates.view(9,16,1536)[:,i,None] if i in g['layers'] else p
    new=l.live(min(g['layers']),mlp=edit,width=9)
    lp=logits(w,l.h).log_softmax(1)
    d=t.stack([(lp.exp()*(lp-logits(w,a).log_softmax(1))).sum(1) for a in new])
    passed=(d[:4]>=.7)&(d[4:8]<=.2)&(d[-1]>=.7)&hit
    return dict(size=[len(s) for s in sets],old=len(g['units']),error=err,eligible=hit.sum(),hits=passed.sum(1),
        stats=ci(d.T),excess=ci(passed[0].float()-passed[1:].float().mean(0)),dot=(lp.argmax(1)==vocab['.']).sum())
def sound(w):
    l=Cache(w,article,I([16]*256))
    lp=logits(w,l.h).log_softmax(1)
    def score(q):
        d=q[:128]-q[128:]
        halves=[]
        for v,c in zip(labels[::2],labels[1::2]):
            m=min(len(v),len(c))
            halves.append((d[:,v[:m]]-d[:,c[:m]]).mean(1))
        return t.stack(halves,1)
    b=score(lp);res=[]
    for r in sounds:
        h=l.knock(l.ix,r)
        q=logits(w,h).log_softmax(1)
        res.append(t.cat([b-score(q),(lp[:128].exp()*(lp[:128]-q[:128])).sum(1,True)],1))
    out=t.stack(res)
    return dict(size=[len(s) for s in sounds],baseline=ci(b,3),cost=ci(out[:2].transpose(0,1),3),excess=ci((out[:2]-out[2:].mean(0)).transpose(0,1),3))
def division(w):
    L=Cache(w,x,n)
    miss=lambda h:(logits(w,h).argmax(1)!=target).view(-1,2).float()
    base=miss(L.h)
    vals=[]
    for off in [0,113,355,711,881,1267]:
        q=chosen//1536*1536+(chosen+off)%1536
        # Replace excluded shifted controls with next eligible distinct neighbour.
        while (~mask.flatten()[q]).any():
            q=t.where(mask.flatten()[q],q,q//1536*1536+(q+1)%1536)
        vals.append(miss(L.knock(L.ix,q))-base)
    effect=vals[0]-t.stack(vals[1:]).mean(0)
    delta=effect[:,0]-effect[:,1]
    ix=divisor[:,0].unique()
    cluster=divisor[:,0,None]==ix
    return dict(size=len(chosen),pairs=len(base),clean=1-base.mean(0),joint=(base.sum(1)==0).sum(),d=ci(effect),
        clusters=len(ix),by_divisor=ci((delta[:,None]*cluster).sum(0)/cluster.sum(0),3),raw=ci(delta))
if __name__=='__main__':run(lambda k,w:dict(url=urls(w),sound=sound(w),div=division(w)))
