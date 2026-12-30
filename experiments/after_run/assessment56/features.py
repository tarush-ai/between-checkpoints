from lib import *
v={s:i for i,s in enumerate(src('vocab'))}
hosts=arr('hosts')[128:256,:8].long()
nouns=[v[' '+s] for s in src('nouns') if s not in ('wall','gate') and ' '+s in v and ' '+s+'s' in v]
sel=I(nouns)[t.randperm(len(nouns),device=gpu,generator=t.Generator(device=gpu).manual_seed(412))[:96]]
codes=T([[-1.,1,-1,1],[-1.,-1,1,1],[1.,-1,-1,1]])
def measure(w,j):
    suffix=sel.view(2,12,4)[j][:,I([[0,2],[0,3],[1,2],[1,3]])]
    X=t.cat([hosts[None,:,None].expand(12,128,4,8),suffix[:,None].expand(12,128,4,2)],-1)
    h=unit(layers(w,w['wte.weight'][X.reshape(-1,10)],0,9 if j==0 else 16)[:,-1]).view(12,128,4,384)
    tr,te=h.split([48,80],1)
    contrasts=lambda x:(t.einsum('ahcd,fc->afhd',x,codes)/4).flatten(0,1)
    U=unit(contrasts(tr).mean(1));V=unit(contrasts(te).mean(1))
    def accuracy(u):
        z=t.einsum('ahcd,afd->afhc',te-tr.mean((1,2))[:,None,None],u.view(12,3,384))
        return (z*codes[:,None]>0).float().mean(-1).view(36,80).T
    sign=2*t.randint(2,(36,48,1),device=gpu,generator=t.Generator(device=gpu).manual_seed(44))-1
    a=accuracy(U);b=accuracy(unit((contrasts(tr)*sign).mean(1)))
    return dict(acc=ci(a,4.85),above=ci(a-b,4.85),align=(U@V.T).argmax(1)==A(36))
run(lambda k,w:dict(panels=[measure(w,j) for j in range(2)]))
