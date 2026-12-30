"""C17. Downsampling can invent adjacency. Same eligible endpoints, identical winner definition."""
from common11 import *
def run(s):
    q=[prior(k) for k in policy.observations]
    d=t.cat([x['dates'] for x in q])
    loc=t.cat([x['site'] for x in q])
    y=t.cat([x['peak'] for x in q])
    grid=t.cat((ar(1)*0,T(prior('admit')['legal'],I)))
    g=t.searchsorted(d,grid)
    assert t.equal(d[g],grid)
    on=d[1:]-d[:-1]==1
    stable=(loc[1:]==loc[:-1])&(y[1:]*y[:-1]<0)&on[:,None]
    rows=[]
    for stride in (2,4,5,10,20):
        indices=t.isin(d,grid) if stride==20 else (d%stride==0)
        gi=ar(len(d))[indices]
        e=(gi.diff()==d[gi].diff())
        a,b=gi[:-1][e],gi[1:][e]
        assert (b-a<=20).all()
        scans=[]
        for u in ar(len(a)).split(180):
            m,n=a[u],b[u]
            yes=(loc[m]==loc[n])&(y[m]*y[n]<0)
            p,j=yes.nonzero().T
            m,n=m[p],n[p]
            ix=t.minimum(m[:,None]+ar(21),n[:,None])
            sol=loc[ix,j[:,None]]
            val=y[ix,j[:,None]]
            same=sol[:,1:]==sol[:,:-1]
            flip=val[:,1:]*val[:,:-1]<0
            returns=sol[:,1:]==sol[:,:1]
            found=(same & flip & returns).any(1)
            always=(sol==sol[:,:1]).all(1)
            C=sol.sort(1).values
            count=(C[:,1:]!=C[:,:-1]).sum(1)
            guard=(val[:,[0,-1]].abs().amin(1)>.001)
            assert ((sol[:,0]==sol[:,-1])&(val[:,0]*val[:,-1]<0)).all()
            scans.append(t.stack([d[m],d[n],j,sol[:,0].long(),always.long(),found.long(),count,
                    (~same).sum(1),guard.long(),(sol[:,1:]!=sol[:,:1]).sum(1)],1))
            tick()
        samples=t.cat(scans)
        result=[]
        for take in (samples[:,0]>=0,samples[:,0]<9684,(samples[:,0]>=9684)&(samples[:,0]<19368),samples[:,0]>=19368,samples[:,8]>0):
            xx=samples[take]
            result.append(t.stack([take.sum(),xx[:,4].sum(),xx[:,5].sum(),(xx[:,6]>=2).sum(),xx[:,6].sum(),xx[:,7].sum(),xx[:,9].sum()]))
        rows.append(t.stack(result))
        if stride==20:
            assert len(samples)==7298 and stable.sum()==394
            send=samples
            j=samples[:,6].argmax()
            m=t.searchsorted(d,samples[j,0]);n=t.searchsorted(d,samples[j,1])
            seq=ar(int(n-m)+1)+m
            addr=visible().nonzero()[samples[j,2]]
            emit("EXAMPLE",[addr,d[seq],loc[seq,samples[j,2]],y[seq,samples[j,2]]])
    return dict(all_adjacent=stable.sum(),stride=[2,4,5,10,20],rows=t.stack(rows)),dict(sites=send)

