"""Does the offset do work? Matched local suffix with a variable source answer."""
from search28 import sample
from lab28 import *
def fixed(split,variant=0,short=False):
    # Source cue pair constant across families, final key identical even across directions.
    x,y,(a,b)=menus(split,seed=28410+20*variant)
    A=t.rand(48000,device=D,generator=gen(28450+variant)).topk(16).indices+32
    pos=7 if split in (2,4) else 8
    A=A.view(2,8)[:,:pos].clone()
    A[1,-3:]=A[0,-3:]
    x[:,a-pos:a]=A[0];x[:,b-pos:b]=A[1]
    x[:,-pos:]=A[ar(len(x))%2]
    if short:
        q,_,_=menus(split,task=1,seed=28410+20*variant)
        x[:,-pos:-4]=q[:,-pos:-4]
    return x,y
def select(item):
    x,y=fixed(0)
    E=[End(physical(k),x) for k in item['models']]
    out=[]
    for l in [1,2,3,5,7,9,11,14]:
        u=allowed(l)
        raw=E[0].prod[l]
        scale=params(E[0].w,l)[0].norm(dim=0)
        value=raw.mean(0).abs()/raw.std(0).clamp_min(1e-8)
        J=u[value[u].argsort(descending=True,stable=True)].reshape(-1,2)
        a,z=sample(E[0],y,l,J)
        b,_=sample(E[1],y,l,J)
        mask=(a[:,0]<.0004)&(a[:,1]>.00125)&(b[:,0]>.00125)
        score=t.minimum(.0005/a[:,0].clamp_min(.00001),t.minimum(a[:,1],b[:,0])/.001)
        pick=(mask*100+score).argsort(descending=True,stable=True)[:4]
        valid(l,J)
        out.append(dict(l=l,hits=mask.sum(),n=len(J),first=a[pick],last=b[pick],pairs=J.gather(1,z.argsort(1,descending=True))[pick],
            control=J[at(len(J),28740+l)[0]],merit=score[pick]))
    return dict(rows=out,ages=item['models'],test='both calibrations and both panels, no held reselection')
def run(item):return select(item)
