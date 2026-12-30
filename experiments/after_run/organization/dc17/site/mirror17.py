"""Case-control comparison at identical endpoints, including simultaneous alternative winners."""
from common11 import *
def run(s):
    obs0=[prior(x) for x in policy.observations]
    d=t.cat([x['dates'] for x in obs0])
    site=t.cat([x['site'] for x in obs0])
    peak=t.cat([x['peak'] for x in obs0])
    del obs0
    a0=prior('alias')['sites']
    a=a0[(a0[:,1]-a0[:,0])==20]
    # Every reversal with exactly 20 intervening updates
    ix=t.searchsorted(d,a[:,0])
    tip=a[:,2]
    unit=visible().nonzero()[:,0]
    assert (d[ix+20]==a[:,1]).all()
    def trace(i,j):
        path=site[i[:,None]+ar(21),j[:,None]].long()
        y=peak[i[:,None]+ar(21),j[:,None]]
        assert t.equal(path[:,0],path[:,-1])
        group=lambda x:t.bucketize(x.contiguous(),T([64,160,192,208],I),right=True)
        same=path==path[:,:1]
        family=group(path)==group(path[:,:1])
        return t.stack([same.all(1).long(),(~same).sum(1),path.diff(dim=1).count_nonzero(1),
                        family.all(1).long(),(~family).sum(1)],1)
    controls=[];gaps=[]
    for indices in ar(len(ix)).split(240):
        i=ix[indices];j=tip[indices]
        y,z=peak[i],peak[i+20]
        block=(unit[None]==unit[j,None])
        slot=(site[i]==site[i,j][:,None])&(site[i+20]==site[i,j][:,None])
        eligible=block&slot&(y*y[ar(len(i)),j][:,None]>0)&(y*z>0)
        dist=t.maximum((y/y[ar(len(i)),j][:,None]).abs().log().abs(),(z/z[ar(len(i)),j][:,None]).abs().log().abs())
        minimum,u=dist.masked_fill(~eligible,t.inf).min(1)
        controls.append(u);gaps.append(minimum)
        tick()
    u=t.cat(controls);g=t.cat(gaps)
    ok=g<=T(2).log()
    raw=trace(ix,tip)
    assert t.equal(raw[:,0],a[:,4]) and t.equal(raw[:,2],a[:,7])
    v=trace(ix[ok],u[ok])
    assert (peak[ix[ok],u[ok]]*peak[ix[ok]+20,u[ok]]>0).all()
    assert (tip[ok]!=u[ok]).all()
    y=t.stack([raw[ok],v])
    info=[];draw=[]
    rank=a[:,0]*3//29052
    for j in range(3):
        bank=a[rank==j,0].unique()
        ids=bank[at(len(bank),179965+j)[:12]]
        draw.append(ids)
        flag=rank[ok]==j
        info.append(dict(frame=len(bank),selected=ids,original=(rank==j).sum(),matches=flag.sum(),total=y[:,flag].sum(1)))
    dates=t.cat(draw)
    days=a[ok,0]
    months=days.unique()
    dif=y[1,:,0]-y[0,:,0]
    sample=t.stack([dif[days==w].double().mean() for w in months])
    roster=t.cat([a[:,:4],t.where(ok,u,-1)[:,None]],1)
    return dict(count=len(ix),available=g.isfinite().sum(),valid=ok.sum(),unique=t.stack([days,u[ok]],1).unique(dim=0).size(0),
          totals=y.sum(1),gap=quant(g[ok]),windows=len(months),unweighted=sample.mean(),width=3.5*sample.std()/T(len(months)).sqrt(),
          per=info,draw=dates,inspect=t.cat([dates,T([40],I)]).unique()),dict(roster=roster,endpoints=peak[ix[:,None]+T([0,20],I),tip[:,None]])
