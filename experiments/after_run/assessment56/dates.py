from common import *
ok=t.tensor(M['calendar'],device=gpu,dtype=t.bool)
K=t.arange(len(ok),device=gpu)
saved=ok&((K%20==0)|(K==29052))
assert saved.sum()==1248
picked=t.zeros_like(saved)
seq=[]
def choose(x,a,b):
    m=saved&~picked&(K>=a)&(K<=b)
    assert m.any()
    i=(K-x).abs().masked_fill(~m,1000000).argmin()
    picked[i]=True;seq.append(i)
for target in [0,240,1000,5000,8000,14400,22500,29052,28800]:
    choose(target,0,29052)
for a,b,n in [(0,1250,16),(1251,5000,12),(5001,20000,24),(20001,29052,12)]:
    candidates=K[saved&(K>=a)&(K<=b)]
    while picked[candidates].sum()<n:
        chosen=K[picked&(K>=a)&(K<=b)]
        i=(candidates[:,None]-chosen).abs().amin(1).argmax()
        picked[candidates[i]]=True
def order(grid,init):
    use=t.zeros_like(saved); use[init]=True
    L=[init]
    while use.sum()<grid.sum():
        cand=K[grid&~use]
        a=K[use]
        x=(cand[:,None]-a).abs().amin(1).argmax()
        use[cand[x]]=True
        L.append(cand[x:x+1])
    return t.cat(L)
q=order(picked,t.stack(seq))
assert len(q)==64
data={str(i):q[:i].sort().values.tolist() for i in [8,16,32,64]}
data.update(pilot=q[:8].sort().values.tolist(),more=q[8:].sort().values.tolist(),parity=[240,14400,29052],final=[29052],zero=[0],cal=[240,5000,14400,28800,29052])
save(**{'calendar.json':data})
