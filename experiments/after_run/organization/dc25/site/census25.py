from common11 import *
N=29053
def ss(x):return t.nn.functional.pad(x.long().cumsum(0),(1,0))
def split(x):
    first=t.cat([ar(1),x.nonzero().flatten()+1])
    return first,t.cat([first[1:],T([len(x)+1],I)])-1,ss(x)
def run(item):
    origin=prior('admit')
    steps=T(origin['visible'],I);units=visible().flatten().nonzero().flatten()
    assert len(steps)==25265 and len(units)==23521
    ok=t.isin(ar(N),steps);gap=(~ok).long().cumsum(0)
    assert (steps.diff()!=1).sum()==100 and not ok[6240]
    grids={'phase20':steps[steps%20==0],'phase240':steps[steps%240==0],
       'released':steps[((steps%1250==0)&(steps<=28750))|(steps==29042)],
       'save':steps[(steps%20==0)|(steps==29052)],'restart':T(origin['restarts'],I),'terminal':steps[-1:]}
    full=[];by=[];flags={};coverage=[];spans=[];witness=[];byage=[];counts=[]
    overall=t.zeros(5,2,24576,dtype=t.bool,device=D)
    activity=t.zeros(3,24576,dtype=t.bool,device=D)
    for task in range(5):
        q=t.frombuffer(bytearray(h.raw('runs'+str(task))),dtype=t.int32).cuda().view(-1,6).long()
        u,a,b,s,omit,cs=q.T
        assert ((a<=b)&ok[a]&ok[b]&(gap[a]==gap[b])&visible().flatten()[u]&(s.abs()==1)).all()
        assert ((u.diff()>0)|((u.diff()==0)&(a[1:]>b[:-1]))).all()
        l=(a==0)|~ok[(a-1).clamp_min(0)];r=(b==N-1)|~ok[(b+1).clamp_max(N-1)]
        assert t.equal(l|r,cs.bool())
        d=b-a+1;e=d>=3;c=e&~l&~r
        assert e.sum()==[161057,167889,168119,168089,140892][task]
        overall[task,0,u.unique()]=True;overall[task,1,u[e].unique()]=True
        full.append(dict(task=task,fragments=len(q),hits=d.sum(),episodes=e.sum(),bounded=c.sum(),left=(l&e).sum(),right=(r&e).sum(),
            both=(e&l&r).sum(),units=overall[task,0].sum(),episode_units=overall[task,1].sum(),days=quant(d[e]),negative=(e&(s<0)).sum()))
        for age in range(3):
            f=((a*3//29052).clamp_max(2)==age)&e
            exposure=((a*3//29052).clamp_max(2)<=age)&((b*3//29052).clamp_max(2)>=age)
            activity[age,u[exposure].unique()]=True
            byage.append(dict(task=task,third=age,starts=f.sum(),bounded=(f&c).sum(),days=exposure.sum(),
                 by_layer=t.bincount(u[f]//1536,minlength=16),units_per_layer=t.bincount(u[f].unique()//1536,minlength=16)))
        for name,g in grids.items():
            assert ok[g].all() and (g.diff()>0).all(),name
            A=t.searchsorted(g,a.contiguous());B=t.searchsorted(g,b.contiguous(),right=True)-1
            i=(A<=B).nonzero().flatten();x=A[i];y=B[i]
            change=(u[i].diff()!=0)|(s[i].diff()!=0)|(gap[g[x]].diff()!=0)|(x[1:]!=y[:-1]+1)
            p,z,G=split(change)
            first=g[x[p]];last=g[y[z]];n=y[z]-x[p]+1
            err=(first[G]-a[i]).abs()+(last[G]-b[i]).abs()
            score=((N-(y-x+1))*(2*N)+err)*N+a[i]
            score.masked_fill_(~e[i],2**62)
            best=t.full_like(n,2**62).scatter_reduce_(0,G,score,'amin')
            chosen=(score==best[G])&e[i]
            owner=i[chosen];v=G[chosen]
            assert len(v)==len(v.unique())
            m=t.zeros_like(e);m[owner]=n[v]>=3
            hits=A<=B
            links=t.zeros_like(n).scatter_add_(0,G,e[i].long())
            nw=n>=3
            assert m.sum()==((links>0)&nw).sum()
            by.append(dict(task=task,grid=name,visits=len(g),sample_hits=(y-x+1).sum(),contact=(hits&e).sum(),
                   recovered=m.sum(),missed=(~m&e).sum(),missed_bounded=(~m&c).sum(),nominated=nw.sum(),
                   merged=((links>1)&nw).sum(),unmatched=((links==0)&nw).sum(),isolated=((B-A>=2)&e).sum(),
                   missed_long=(~m&(d>=60)).sum(),no_contact=(~hits&e).sum()))
            if name in ('phase20','phase240','released'):
                flags[str(task)+name]=(hits[e].byte()+2*m[e].byte()+4*l[e].byte()+8*r[e].byte()).contiguous()
                for j in ((~hits)&c&(d>=5)).nonzero().flatten()[:1]:
                    witness.append(dict(task=task,grid=name,ordinal=j,address=u[j],start=a[j],end=b[j],sign=s[j]))
        print(task,pack(full[-1]),flush=True)
    ever,primary=overall.any(0)
    roster=[]
    def choose(age,label,pool,seed,m):
        for layer in range(16):
            sel=units[(units//1536==layer)&pool[units]]
            out=sel[at(len(sel),seed+layer)[:m]]
            roster.append(dict(third=age,arm=label,layer=layer,addresses=out,draw=len(out),frame=len(sel)))
    choose(-1,'ordinary',visible().flatten(),250901,2)
    choose(-1,'never',~ever,250951,2)
    choose(-1,'fragments',ever&~primary,251001,1)
    for age in range(3):
        choose(age,'active',activity[age],251051+100*age,1)
        choose(age,'quiet',ever&~activity[age],251101+100*age,1)
    for layer in range(16):
        sel=units[units//1536==layer]
        coverage.append(dict(layer=layer,n=len(sel),never=(~ever[sel]).sum(),episode=primary[sel].sum(),hit=ever[sel].sum(),tasks=overall[:,0,sel].sum(1),thirds=activity[:,sel].sum(1)))
    assert not (overall&~visible().flatten()).any()
    return dict(coverage=coverage,byage=byage,grids=grids,rows=by,dense=full,roster=roster,witness=witness,
        hit=ever.sum(),primary=primary.sum(),never=len(units)-ever.sum(),per_unit_tasks=t.bincount(overall[:,0,units].sum(0),minlength=6),
        discovery=steps.numel(),max_gap=steps.diff().max(),spans=t.stack([steps[t.cat([ar(1),steps.diff().ne(1).nonzero().flatten()+1])],steps[t.cat([steps.diff().ne(1).nonzero().flatten(),T([len(steps)-1],I)])]],1)),dict(flags=flags,ever=ever,primary=primary,activity=activity)
