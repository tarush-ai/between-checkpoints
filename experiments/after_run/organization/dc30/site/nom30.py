from lab30 import *
def run(item):
    w=physical(20)
    mask=basic()
    # W20 nominated before later model read. W20-specific synthetic book, no outcome-panel rows.
    u=t.rand(128,48000,device=D,generator=gen(300001)).topk(33,1).indices+31
    u[:,0]=50279
    with t.enable_grad():
        z,m=passnet(w,u[:,:32],explicit=True)
        lp=nn.linear(z[:,-1],w['ff_out.weight']).log_softmax(-1)
        loss=-lp[ar(128),u[:,32]].sum()
        g=t.autograd.grad(loss,[r[2] for r in m.values()])
    rows=[]
    for l in range(16):
        v=allowed(l)
        ordinary=v[at(len(v),300100+l)[:32]]
        rest=v[~t.isin(v,ordinary)]
        score=g[l][:,-1].double().square().mean(0)
        early=rest[score[rest].topk(8).indices]
        rest=rest[~t.isin(rest,early)]
        power=m[l][2][:,-1].double().square().mean(0)
        quiet=rest[power[rest].topk(4,largest=False).indices]
        j=t.cat([ordinary,early,quiet]);valid(l,j)
        assert j.unique().numel()==44
        rows.append(dict(l=l,ordinary=ordinary,early=early,quiet=quiet,n=len(v),prob=32/len(v)))
    return dict(rows=rows,mask=mask,scope='ordinary plus W20 nominees and quiet. No endpoint ranks.')
