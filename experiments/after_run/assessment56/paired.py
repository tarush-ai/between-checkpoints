"""Eligibility sensitivity checks for transferred assays."""
from communities import *
poles=src('poles')['states']
Q=arr('fresh')[1792:2304,:64].long()
hubs2=eligible(src('hubs')['hubs'])
def assess(k,w):
    global fixed
    idx=poles[str(k)]['poles'][0]['idx']
    assert idx==487 and mask[0,idx]
    # Check both signed tails in chunks with separate host indexing.
    p=t.cat([oracle.block(w,0,w['wte.weight'][q],record=True)[1][:,2:,idx] for q in Q.split(64)])
    totals=[]
    for sign in (1,-1):
        a=(p*sign).double()
        ix=a.amax(1).argsort(descending=True)[:64]
        tok=Q[ix,a.argmax(1)[ix]+2]
        counts=t.bincount(tok,minlength=50304)
        totals.append(dict(distinct=(counts>0).sum(),modal=counts.max(),top=counts.argmax(),positive=(a.amax(1)[ix]>0).sum()))
    if k==29052:
        z=arr('article')[1120:1248,:16].long().clone()
        z[:,-1]=vocab[' an']
        B=Cache(w,z,I([16]*128))
        mu=B.z.abs().mean(0).flatten()
        a=sounds[1]
        g=mask.flatten().clone();g[a]=False;g[hubs2]=False
        ix=(a[:,None]//1536==A(len(mu))//1536)&g
        near=(mu[a,None]-mu).abs().masked_fill(~ix,t.inf).topk(5,largest=False).indices.T
        fixed=t.cat([a[None],near])
    L=Cache(w,article,I([16]*256))
    keep=mask.flatten().repeat(13,1)
    keep[6:]=False;keep[6:,hubs2]=True
    keep[A(6)[:,None],fixed]=False;keep[6+A(6)[:,None],fixed]=True
    keep[:,~mask.flatten()]=True
    def edit(i,z):return z*keep.view(13,16,1536)[:,i,None] if i in (4,12) else z
    clean=logits(w,L.h).double().log_softmax(1)
    def contrast(q):
        d=q[:128]-q[128:]
        return t.stack([(d[:,v[:min(len(v),len(c))]]-d[:,c[:min(len(v),len(c))]]).mean(1) for v,c in zip(labels[::2],labels[1::2])],1)
    costs=[];damage=[]
    for y in L.live(4,mlp=edit,width=13):
        q=logits(w,y).double().log_softmax(1)
        costs.append((clean[:128].exp()*(clean[:128]-q[:128])).sum(1))
        damage.append(contrast(clean)-contrast(q))
    C=t.stack(costs);D=t.stack(damage)
    event=(C[:6]>=.7)&(C[6:12]<=.2)&(C[-1]>=.7)
    result=dict(kl=ci(C[[0,6,12]].T,3),hits=event.sum(1),excess=ci(event[0].float()-event[1:].float().mean(0),3),
        sound=ci(D[0],3),soundex=ci(D[0]-D[1:6].mean(0),3),poles=totals)
    # Division group remains a partial replication. Compare joint successes by divisor.
    L=Cache(w,x,n)
    correct=lambda h:(logits(w,h).argmax(1)==target).view(-1,2)
    yes=correct(L.h).all(1)
    d=[]
    for off in (0,113,355,711,881,1267):
        units=chosen//1536*1536+(chosen+off)%1536
        while (~mask.flatten()[units]).any():
            units=t.where(mask.flatten()[units],units,units//1536*1536+(units+1)%1536)
        loss=(~correct(L.knock(L.ix,units))).float()
        d.append(loss[:,0]-loss[:,1])
    pt=(d[0]-t.stack(d[1:]).mean(0))[yes]
    ds=divisor[yes,0]
    group=ds[:,None]==ds.unique()
    m=group.size(1)
    result.update(n=len(pt),divisors=m)
    if m>=10:result.update(bydiv=ci((pt[:,None]*group).sum(0)/group.sum(0),3),byitem=ci(pt,3))
    return result
run(assess,dates=list(reversed(M['model_dates'])))
