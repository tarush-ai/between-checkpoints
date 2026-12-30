import torch as t,json
from pathlib import Path as P
def raw(b):return t.frombuffer(bytearray(b),dtype=t.uint8).cuda()

def select():
    gen=t.Generator(device='cuda').manual_seed(181226)
    ends=t.arange(2516,3251,16,device='cuda')
    targets=t.tensor([2688,2796,3207],device='cuda')
    eligible=ends[((ends[:,None]-targets).abs()>15).all(1)]
    random=eligible[t.randperm(len(eligible),generator=gen,device='cuda')[:3]]
    pool=eligible[~t.isin(eligible,random)]
    def obs(i):
        return raw(P(f'observer-{i:05d}.bin').read_bytes()).view(t.float32).view(250,2,16,3,1536)[:,:,1,2,396].mean(1)
    signal=t.cat([obs(i) for i in (2500,2750,3000)])
    def contrasts(steps):
        w=signal[steps[:,None]-2501+t.arange(-15,1,device='cuda')]
        return w[:,8:].mean(1)-w[:,:8].mean(1)
    quiet=pool[contrasts(pool).abs().argsort(stable=True)[:3]]
    units=t.randperm(1536,generator=gen.manual_seed(181227),device='cuda')
    units=t.cat([units[units==396],units[units!=396][:3]])
    return dict(target=targets.tolist(),random=random.tolist(),quiet=quiet.tolist(),units=units.tolist(),
        denominator=len(eligible),contrasts=contrasts(t.cat([targets,random,quiet])).tolist())

def thin(mean,freq):
    # [time,unit], fixed evaluation only. Internal runs with both edges observed.
    assert mean.shape==freq.shape and len(mean)==751
    assert t.isfinite(mean).all() and t.isfinite(freq).all()
    out={}
    for stride in (1,2,4,8,16,32,64):
        for offset in range(stride):
            idx=t.arange(offset,len(mean),stride,device='cuda')
            sign=mean.sign()
            changes=((sign[:-1]*sign[1:])<0).int()
            cs=t.nn.functional.pad(changes.cumsum(0),(0,0,1,0))
            counts=cs[idx[1:]]-cs[idx[:-1]]
            same=(sign[idx[1:]]*sign[idx[:-1]])>0
            zero=t.nn.functional.pad((sign==0).long().cumsum(0),(0,0,1,0))
            supported=(zero[idx[1:]+1]==zero[idx[:-1]])
            hidden=t.where(same & supported,counts//2,0).sum(0)
            active=(freq[idx]>=.5)
            events=[]
            for a in active.T:
                rise=((~a[:-1])&a[1:]).nonzero().flatten()
                fall=(a[:-1]&(~a[1:])).nonzero().flatten()
                bracket=lambda x:t.stack((idx[x]+2501,idx[x+1]+2500),1)
                on,off=bracket(rise),bracket(fall)
                if len(off) and a[0]:off=off[1:]
                closed=on[:len(off)]
                duration=t.stack((off[:,0]-closed[:,1],off[:,1]-closed[:,0]),1)
                events.append(dict(on=on.tolist(),duration=duration.tolist(),edge_active=a[[0,-1]].tolist()))
            out[f'{stride}/{offset}']=dict(hidden=hidden.tolist(),events=events)
    return out
if __name__=='__main__':
    with open('controls02.json','x') as f:json.dump(select(),f)
