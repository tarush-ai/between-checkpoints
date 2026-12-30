"""Fresh held copy and key retrieval. Independent calibration per direction."""
from engine27 import *
from project27 import pin
def bank(task):
    r=t.rand(64,48000,generator=gen(270137+task),device=D).topk(40,1).indices+32
    l,j,m=(12,22,8) if task==0 else (9,21,2)
    if task:r[:,j-1]=r[:,l-1] # match only on the two-token key
    p=r[:,:32].clone();p[:,0]=50279
    x=p.repeat_interleave(2,0)
    x[::2,-m:]=r[:,l-m:l];x[1::2,-m:]=r[:,j-m:j]
    y=t.stack([r[:,[l,j]],r[:,[j,l]]],1).flatten(0,1)
    assert t.equal(x[::2,:-m],x[1::2,:-m]) and (y[:,0]!=y[:,1]).all()
    return x,y
def clean(c,y):
    return rawscore(c.w,c.clean,y)
def reader(w,c,y):
    # Segment test on the complete output matrix. Common normalized state, no bias.
    assert not any('bias' in z for z in w[10])
    v=norm(c.end.double(),w[10]['ln_f.weight'].double())
    eq=(v-c.clean.double()).abs().max()
    def pair(i):
        m=w[i]['ff_out.weight'][y].double()
        return (v*(m[:,0]-m[:,1])).sum(-1)
    a,b=pair(0),pair(20)
    delta=b-a
    tol=.0005
    def solve(target):
        x=((target-a)-tol)/delta;z=((target-a)+tol)/delta
        low=t.where(delta!=0,t.minimum(x,z),((target-a).abs()>tol).double()*2)
        high=t.where(delta!=0,t.maximum(x,z),t.ones_like(x))
        out=[]
        for sl in (slice(64,84),slice(0,64),slice(64,None),slice(None)):
            L,i=low[sl].max(0);R,j=high[sl].min(0)
            out.append(t.stack([L.clamp_min(0),R.clamp_max(1),i,j]))
        return t.stack(out)
    placebo=solve(a+.37*delta)
    assert (placebo[:,0]<=.37).all() and (placebo[:,1]>=.37).all()
    y10=pair(10)
    lp=rawscore(w[10],c.clean,y)[:,2]
    diff=(lp-y10).abs().max()
    independent=nn.linear(v,w[10]['ff_out.weight'].double()).gather(1,y)
    assert ((independent[:,0]-independent[:,1])-y10).abs().amax()<1e-9
    bounds=solve(y10)
    fit=(bounds[0,0]+bounds[0,1])*.5
    return dict(bounds=bounds,placebo=placebo,normalization=eq,fp32_gap=diff,
         fit_error=(y10-a-fit*delta)[:64].abs().max(),mid_error=(y10-a-.5*delta)[:64].abs().max(),
         half=solve(a+.5*delta),edge=solve(a),last=solve(b),
         independent=pin(t.stack([a,b,y10])))
def probes(w,u):
    banked=[bank(i) for i in (0,1)]
    x,y=banked[0]
    C=[End(z,x) for z in w]
    A=t.stack([t.cat([c.prod[l][:64,u[l]] for l in range(16)],1) for c in C]).double()
    assert A.isfinite().all()
    L=t.stack([clean(c,y) for c in C])
    calibration=(L[:,64:,2]>0).reshape(21,32,2).sum(1)
    reader0=reader(w,C[10],y)
    return C,A,L,calibration,reader0,banked
