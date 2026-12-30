"""Retrospective comparison of contemporaneous, change and later responses at identical contacts."""
from score30 import *
def signed(y,p):
    assert p.shape[:-1]==y.shape
    t0=y[...,None]*p
    n=y.numel()
    return dict(n=n,correct=(t0>0).reshape(n,-1).sum(0),ties=(t0==0).reshape(n,-1).sum(0),
        mae=(p-y[...,None]).abs().reshape(n,-1).mean(0))
def frame(v):
    a=t.stack([u['start'][:,:32] for u in v]).double()
    b=t.stack([u['later'][:,:32] for u in v]).double()
    f=a[...,0];later=b[...,0]
    test=a[...,7:11];moved=later-f
    d=(f*test[...,0]>0)
    c=t.stack([u['pair'] for u in v])
    ident=c[:,0,:,1];post=c[:,0,:,4]
    aa=signed(f,test);bb=signed(later,t.cat([test,f[...,None]],-1))
    cc=signed(moved,test-f[...,None])
    direct=((f.sign()==test[...,0].sign())&(f!=0)).sum()
    assert aa['correct'][0]==direct
    alt=(test[...,0]-f).sign()
    strong=moved.abs()>.001
    hard=(f.abs()>.001)
    return dict(now=aa,later=bb,motion=cc,now_strong=hard.sum(),now_hits=(d&hard).sum(),
        large=strong.sum(),change_hits=((alt==moved.sign())&strong).sum(),flip=(f*later<0).sum(),
        future_if_good=((test[...,0]*later>0)&d).sum(),failure_after_good=((post*ident<0)&d.gather(-1,t.stack([u['selection'] for u in v]))).sum(),
        deletion_sign_conflicts=(post*ident<0).sum(),selected_correct=d.gather(-1,t.stack([u['selection'] for u in v])).sum())
def run(item):
    banks=[prior('p'+str(k)) for k in keys]
    for i in [0,1]:banks[i].update(prior('r'+str(keys[i])))
    wide=t.cat([banks[i]['individual'].double() for i in held])
    peak=(wide[:,0,4]>wide[:,1,4]).long()
    lo=wide[ar(len(wide)),peak]
    hi=wide[ar(len(wide)),1-peak]
    mask=(hi[:,4]-lo[:,4])>.25
    z=(hi[:,1].square()*(1+hi[:,4])>lo[:,1].square()*(1+lo[:,4]))&mask
    favorable=(hi[:,8]>lo[:,8])&mask
    expected=receipt('stress')['wide']
    assert int(z.sum())==expected['larger'] and int(favorable.sum())==expected['favorable']
    return dict(held=frame([banks[i] for i in held]),rows=[dict(k=k,**frame([v])) for k,v in zip(keys,banks)],
        check=dict(wide=mask.sum(),larger=z.sum(),favorable=favorable.sum(),both=(z&favorable).sum()),
        directions='true shifted repeated random, plus last measured in later column')
