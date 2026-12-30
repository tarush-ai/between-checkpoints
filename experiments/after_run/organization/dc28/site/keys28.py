"""Second cue construction. Choose solely by calibrated behavior, before searching again."""
from lab28 import *
def menu(split,code,cal=False):
    n=128 if cal or split==0 else 256
    seed=288000+100*code+10*int(cal)+split
    pool=t.rand((n,48000),device=D,generator=gen(seed)).topk(32,1).indices+32
    pool[:,0]=50279
    a,b=(10,21) if split!=2 else (9,19)
    x=pool.repeat_interleave(2,0)
    K=(at(48000,2880000+code)[:16]+32).view(2,8)
    m=7 if split==2 else 8
    x[:,a-m:a]=K[0,-m:];x[:,b-m:b]=K[1,-m:]
    x[:,-m:]=K[ar(len(x))%2,-m:]
    y=pool[:,[a,b]]
    return x,t.stack([y,y.flip(1)],1).flatten(0,1)
def run(item):
    w=[physical(k) for k in item['models']]
    trials=[]
    for code in range(12):
        parts=[menu(i,code,True) for i in (1,2)]
        x=t.cat([r[0] for r in parts]);y=t.cat([r[1] for r in parts])
        s=t.stack([scores(u,End(u,x).clean,y)[0,:,1] for u in w])
        trials.append((s>0).double().view(len(w),2,128,2).mean(2))
    cal=t.stack(trials)
    # Maximize the worse of two directions and both constructions over early and late.
    v=cal.amin((2,3));q=t.minimum(v[:,:-1],v[:,-1:])
    rank=(q>=.75).double()*10+q-ar(q.shape[1])*.15
    u=rank.argmax()
    i,j=int(u//q.size(1)),int(u%q.size(1))
    return dict(calibration=cal,selected=i,early=item['models'][j],late=item['models'][-1],support=q[i,j]>=.75)
