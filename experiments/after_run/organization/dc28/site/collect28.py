"""Supported native replays. Same clean query and same terminal-site finite edit over time."""
from lab28 import *
def channels(w,x):
    z,m=passnet(w,x[:,:1],grad=False,explicit=True)
    a=t.stack([(p+o)[:,0].double().abs() for p,_,_,o in m.values()])
    return a.mean(1),a.sort(dim=2,stable=True).values[:,:,191].mean(1)
def entry(a,b):
    r=a/b[:,:,None]
    e=(r[5:]>=10)&(r[4:-1]<10)&(r[:-5]<10)
    falling=(a[5:]<a[4:-1])&(a[5:]<a[:-5])
    ok=e&falling
    tr=T([315,343,270],I)
    ids=ok.nonzero()
    rows=[]
    for i,l,u in ids[:8].tolist():
        j=T([i,i+4,i+5],I)
        rows.append(dict(index=[i+5,l,u],a=a[j,l,u],b=b[j,l],r=r[j,l,u],rank=1+(a[j,l]>a[j,l,u,None]).sum(1)))
    return dict(entrants=e.sum(),hits=ok.sum(),eligible=e.numel(),fixed=((a[5:]/b[4:-1,:,None]>=10)&ok).sum(),
        absolute=((a[5:]>=10)&ok).sum(),trio=ok[:,:,tr].sum(),examples=rows,
        triple=a[:,[3,5,15]][:,:,tr],background=b[:,[3,5,15]])
def events(cost,tv,win):
    # input [time,edit,row]. Compare all interior measurements to the same initial distribution.
    high=cost>=.001;low=cost<=-.001
    stable=(tv<=.01)&(win==win[:1])
    complete=stable.all(0)
    sustain=stable.to(I).cumprod(0).bool()
    paths=high[0]&low
    back=high.flip(0).to(I).cumsum(0).flip(0)>0
    anyback=(paths&back).any(0)
    transient=anyback&complete
    seen=(high.to(I).cumsum(0)>0)&low
    return dict(n=win.size(1),eligible=high[0].sum(1),endpoint_stable=stable[-1].sum(),stable=complete.sum(),
        endpoints=(paths[-1]&stable[-1]).sum(1),complete_switch=(paths[-1]&complete).sum(1),
        earlier=(seen.any(0)&complete).sum(1),transient=transient.sum(1),returns=anyback.sum(1),
        interior=(paths.any(0)&complete).sum(1),to_event=(paths&sustain[:,None]).any(0).sum(1),
        stable_edges=(stable[1:]).sum(),excursions=paths.any(0).sum(1),
        witness=[dict(j=j,i=i,cost=cost[:,j,i],tv=tv[:,i]) for j,i in transient.nonzero()[:3].tolist()],
        tv=quant(tv[-1]),max_tv=quant(tv.max(0).values))
def sweep(ring,cfg):
    t.backends.cuda.matmul.allow_tf32=False
    start=cfg['windows'][0];assert list(ring)==list(range(start,start+21))
    x=natural()[128:];p=[menus(j) for j in (1,2)]
    q=t.cat([y[0] for y in p]);y=t.cat([y[1] for y in p])
    refs=receipt('search')['rows'];J={j['l']:T(j['candidates'][0],I) for j in refs}
    edits=[(7,439),(9,105),(11,1399),(13,576)]
    for l,u in edits:valid(l,T([u],I))
    for l,u in J.items():valid(l,u)
    a=[];b=[];cost=[];tv=[];win=[];trace=[];margins=[];acc=[]
    for k,w in ring.items():
        c,d=channels(w,x);a.append(c);b.append(d)
        fit=End(w,menus(0)[0]);e=End(w,q)
        base=dist(w,e.clean);winning=base.argmax(1)
        if k==start:first=base.exp()
        win.append(winning);tv.append((base.exp()-first).abs().sum(1)*.5)
        def read(lp):return lp.gather(1,y)
        u=read(base)
        acc.append((u[:,0]>u[:,1]).view(2,256,2).double().mean(1))
        responses=[]
        for l,unit in edits:
            v=after(e,l)
            alt=e.suffix(l,v-write(e,l,T([unit],I)))
            responses.append(u-read(dist(w,alt)))
        changes=t.stack(responses)
        cost.append(changes[:,:,0])
        margins.append((changes[:,:,0]-changes[:,:,1]).mean(1))
        local=[]
        for l,j in J.items():
            v=after(e,l)
            mean=write(fit,l,j).mean(0)
            alt=e.suffix(l,v-write(e,l,j)+mean)
            val=(u-read(dist(w,alt)))[:,0].view(2,512)
            local.append(t.stack([val.abs().mean(1),val.mean(1)]))
        trace.append(t.stack(local))
    A=t.stack(a);B=t.stack(b);C=t.stack(cost)
    V=t.stack(tv);W=t.stack(win)
    events0=[events(C[:,:,s],V[:,s],W[:,s]) for s in (slice(None,512),slice(512,None))]
    return dict(start=start,layers=list(J),edits=edits,channels=entry(A,B),acc=t.stack(acc),cases=events0,
         cost=C.mean(2),margin=t.stack(margins),trace=t.stack(trace)),dict(guard=T([start,len(w)],I))
