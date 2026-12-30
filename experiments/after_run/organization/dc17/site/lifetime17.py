"""Population histories at fixed active sites. Censor at every gap. Distinguish sign from winner."""
from census17 import joined
from common11 import *
def run(s):
    a=joined()
    dates=a["dates"]
    changes=dates.diff()==1
    saved=t.isin(dates,T([0]+prior("admit")["legal"],I))
    public=(dates%1250==0)&(dates<=28750)|(dates==29042)|(dates==29052)
    anchors=saved&((dates%240==0)|(dates==29052)|(dates==5000))
    N0=(dates[1:]*3//29053).clamp_max(2)
    vr=visible().flatten().nonzero().flatten()
    table=[];first=[]
    for l in range(16):
        group=vr//1536==l
        val=a["peak"][:,group]
        sign=val.sign()
        id0=a["site"][:,group].long()
        role=t.bucketize(id0.contiguous(),T([64,128,160,192,208],I),right=True)
        y=val.abs()
        # .001 absolute detector guard, plus within-unit threshold on the first 200 valid dates.
        threshold=(2*y[1:201].median(0).values).clamp_min(.001)
        above=y>threshold
        def one(mask):
            q=above[mask]
            ids=id0[mask]
            v=sign[mask]
            bins=role[mask]
            ix=ar(len(dates))[mask]
            valid=dates[ix].diff()==ix.diff()
            flips=lambda m:(m&valid[:,None]).sum()
            return t.stack([mask.sum(),valid.sum(),q.any(0).sum(),q.sum(),flips(q[1:]&~q[:-1]),flips(ids[1:]!=ids[:-1]),
                flips(bins[1:]!=bins[:-1]),flips(v[1:]*v[:-1]<0),flips((ids[1:]==ids[:-1])&(v[1:]*v[:-1]<0))])
        row=t.stack([one(m) for m in (dates>=0,saved,anchors,public,dates==29052)])
        table.append(row)
        switch=(id0[1:]!=id0[:-1])&changes[:,None]
        back=switch[1:]&switch[:-1]&(id0[2:]==id0[:-2])
        diagnostics=t.stack([t.stack([switch[N0==i].sum(),back[N0[1:]==i].sum(),(changes&(N0==i)).sum()]) for i in range(3)])
        first.append(diagnostics)
        tick()
    layers=t.stack(table)
    diag=t.stack(first)
    emit("LIFETIME",[layers,diag])
    return dict(calendar=layers.sum(0),risk=diag.sum(0)),{}
