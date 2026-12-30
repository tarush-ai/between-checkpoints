"""Exploratory discovery only. Lock candidates before generating any new test family."""
from lab28 import *
def sample(e,y,l,J):
    # Every visible unit enters once. Only finite, physical effects nominate.
    w=e.w
    raw=e.prod[l];o=params(w,l)[0]
    score=[];norms=[]
    def metric(z):
        return nn.linear(z,w['ff_out.weight']).log_softmax(-1).gather(-1,y[:,0].expand(*z.shape[:-1]).unsqueeze(-1))[...,0]
    for u in J.split(12):
        P=raw.T[u]
        msg=t.einsum("gib,gid->gbd",P,o.T[u])
        v=after(e,l)[None]
        z=e.suffix(l,t.cat((v,v-msg+msg.mean(1,True),v-msg)))
        lp=metric(z)
        a,b=(lp[:1]-lp[1:]).chunk(2)
        score.append(t.stack([a.abs().mean(1),b.abs().mean(1),a.mean(1),b.mean(1)],1))
        norms.append((P.abs().mean(2)*o.T[u].norm(dim=-1)))
    return t.cat(score),t.cat(norms)
def run(item):
    x,y,_=menus(0)
    rows=[]
    E=[End(physical(k),x) for k in item['models']]
    for l in (5,14,2,9):
        u=allowed(l)
        # Pair immediate neighbors after sorting by discovery variability, independent of held performance.
        sd=E[0].prod[l].std(0)*params(E[0].w,l)[0].norm(dim=0)
        J=u[sd[u].argsort(stable=True)].reshape(-1,2)
        a,z=sample(E[0],y,l,J)
        b,_=sample(E[1],y,l,J)
        pool=(a[:,0]<.00040)&(b[:,0]>.00125)
        value=b[:,0]*a[:,1].clamp(max=.001)/a[:,0].clamp_min(.0001)
        order=(pool*1e4+value).argsort(descending=True,stable=True)
        selected=order[:6]
        pair=J.gather(1,z.argsort(1,descending=True))[selected]
        valid(l,pair)
        control=J[order[-1]]
        baseline=J[at(len(J),28900+l)[0]]
        print(l,tick(),flush=True)
        rows.append(dict(l=l,n=len(J),success=pool.sum(),nontrivial=(pool&(a[:,1]>.001)).sum(),
          candidates=pair,control=control,random=baseline,first=a[selected],last=b[selected],norm=z[selected]))
    return dict(rows=rows,rule='all six selected per block tested on two independent new banks, no reselection',test_seeds=[28311,28312],sibling=[28110,28111])
