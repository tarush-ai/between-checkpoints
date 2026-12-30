from common11 import *
import lexical26 as L
def run(item):
    bank=json.loads((SITE.parent/'action-bank.json').read_bytes())
    addr=T([r['ids'] for r in bank['addresses']],I).flatten()
    vis=visible().flatten()
    assert len(addr.unique())==512 and vis[addr].all()
    pos=t.searchsorted(vis.nonzero().flatten(),addr)
    matrices=[prior('matrix'+str(i)) for i in range(11)]
    dates=t.cat([m['dates'] for m in matrices])
    y=t.cat([m['role'] for m in matrices])[:,pos]
    windows=[]
    for parent,options in item['options'].items():
        if int(parent) not in (720,11040,19920):continue
        k=T(options,I)
        k=k[k%40==int(parent)%40]
        assert len(k)>=3
        idx=t.searchsorted(dates,k)
        assert t.equal(dates[idx],k) and t.equal(dates[idx+1],k+20)
        churn=(y[idx]!=y[idx+1]).sum(1)
        rank=churn.argsort(descending=True,stable=True)
        order=t.empty_like(rank)
        order[rank]=ar(len(k))
        a=t.zeros_like(k)-1
        ok=(dates[idx-1]==k-20)&(k>int(parent))
        a[ok]=(y[idx[ok]-1]!=y[idx[ok]]).sum(1)
        for l in range(len(k)):
            r=int(order[l])
            windows.append(dict(parent=int(parent),start=k[l],turnover=churn[l],past_turnover=a[l],
                   group='high' if r<2 else 'quiet' if r==len(k)-1 else 'unselected'))
    chunks,used,old=L.make()
    # Replay the public enrollment recipe to exclude all earlier DC25 C4 domains.
    fresh=[]
    for j in [1,2,0]:
        for i in [1,0]:
            raw=chunks[2*j+i];raw=raw[~t.isin(raw[:,1],used)]
            q=L.unique(L.roundtrip(raw[at(len(raw),252501+2*j+i)],j))
            assert len(q)>=640
            used=t.cat((used,q[:640,1]))
            fresh.append((j,i,q[640:]))
    assert used.numel()==used.unique().numel()==7680
    data=[]
    for j,i,q in fresh:
        pool=q[~t.isin(q[:,1],used)]
        p=pool[at(len(pool),261107+j*2+i)]
        used=t.cat((used,p[:,1]))
        text=p[:,3:].clone()
        text[:,31]=L.TOKENS[j][i]
        data.append(text)
    assert len(used)==len(used.unique())
    allrows=t.cat(data)
    assert len(allrows)>=5600,len(allrows)
    x=allrows[at(len(allrows),261708)]
    z=x[:1536].reshape(768,2,33)
    ok=(z[:,0,-1]!=z[:,1,-1])&(z[:,0,:-1]!=z[:,1,:-1]).any(-1)
    z=z[ok][:512]
    assert len(z)==512
    fit=x[1536:5632,:32]
    assert len(fit)==4096
    assert t.cat([fit,z[:,:,:32].flatten(0,1)]).unique(dim=0).size(0)==5120
    return dict(windows=windows,earlier=7680,enrolled=len(x),host_pairs=len(z),fit=len(fit),eligible=512,first=dates[0],last=dates[-1]),dict(language=z.short(),corpus=fit.short())
