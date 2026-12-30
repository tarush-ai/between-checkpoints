"""Unprivileged summary-only interim. No archive or directions."""
from net14 import *
def rows(k,kind):
    return [json.loads(row.split(" ",2)[2]) for row in h.doc("rows"+k) if row.startswith("DATA "+kind+" ")]
def call(y):
    n=len(y)
    med=y.quantile(.5,dim=0)
    loo=t.stack([y[ar(n)!=i].quantile(.5,dim=0) for i in range(n)])
    counts=(y>0).sum(0)
    sign=((med>.05)&(counts*4>=3*n)).long()-((med<-.05)&((y<0).sum(0)*4>=3*n)).long()
    return dict(med=med,sign=sign,positive=counts,loo=t.stack([loo.amin(0),loo.amax(0)]))
def run(s):
    data={}
    for name in policy.inputs[key]:
        if not name.startswith("natural"):continue
        doc=h.doc("report"+name)
        q=[doc[str(i)] for i in policy.held]
        assert all(row["n"]==196512 for row in q)
        panels=rows(name,"PANEL")
        assert [(i,z) for i,z,r in panels]==[(i,z) for i in policy.held for z in (0,1)]
        def val(n):
            f=T([r[n] for i,z,r in panels])
            return f.reshape(6,2,*f.shape[1:]).mean(1)
        curve=val("curve")[:,0]
        grid=curve[:,9:21].amax(-1)
        loss=grid-curve[:,0]
        terms=t.stack([curve[:,0]-curve[:,i] for i in (1,2,3,5,6,7,8)]+[loss],1)
        blocks=T([row["depth"] for row in q])
        ce=T([row["scores"] for row in q])
        pair=T([row["pair"][-1] for row in q]).mean(1)
        assert (curve[:,0]-ce[:,6]).abs().max()<1e-12
        panel=val("panels")
        recovery=(panel[:,:,10]-panel[:,:,1])/panel[:,:,1]
        ctrl=val("controls")
        out=dict(main=call(ce),direction=call(terms),coherent=curve.quantile(.5,dim=0),power=call(val("gate")),
          recovery=call(recovery),globalchange=call(panel[:,:,5]/panel[:,:,1]-1),
          controls=ctrl.mean(0),ctls=call(ctrl[:,:1]-ctrl[:,1:]),counts=val("hit")*2,
          decile=val("decile").mean(0),depth=blocks.quantile(.5,dim=0),
          pair=call(pair),accuracy=T([row["pair"][2] for row in q]).mean(),
          discordant=((ce[:,4]>.05)!=(ce[:,6]>.05)).sum(),pooled=panel.mean(0),angles=call(curve))
        emit("INTERIM",[name,out])
        data[name]=dict(median=out["main"]["med"],sign=out["main"]["sign"],direction=out["direction"]["med"],hit=out["controls"],pair=out["pair"]["med"],gate=out["power"]["med"],recovery=out["recovery"]["med"])
    return data,{}

