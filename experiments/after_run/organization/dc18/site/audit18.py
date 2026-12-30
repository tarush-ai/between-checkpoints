"""Cold numerical cross-check from raw pairs. No common MFU function."""
from pathlib import Path
import json
import torch as t
D="cuda"
def T(a):return t.as_tensor(a,device=D,dtype=t.float64)

def check_power(out):
    # Independent quadrature over sqrt(V). Trapezoid nodes, normalized chi density.
    n,q,p1,p2=T(out['curve_n_q_power_conservative']).T
    df=n-1
    # Midpoints give the origin half-weight implicitly, including the
    # nonzero half-normal density at the origin when n=2.
    grid=(t.arange(500000,dtype=t.float64,device=D)+.5)*(df.max().sqrt()+15)/500000
    logpdf=(df[:,None]-1)*grid.log()[None,:]-grid.square()[None,:]/2
    mass=logpdf.softmax(dim=1)
    def alt(a):
        return (mass*t.special.ndtr(a[:,None]-q[:,None]*grid[None,:]/df.sqrt()[:,None])).sum(1)
    def force(sd):return alt(-T(.99).log()*n.sqrt()/sd)
    err=t.stack([(alt(0*n)-.05).abs(),(force(out['sd_log'])-p1).abs(),(force(out['upper_sd'])-p2).abs()]).max()
    print('CHI_CROSSCHECK',err.item(),flush=True)
    assert err<1e-6
    return float(err)

def audit(docs):
    decision,=[d for n,d in docs.items() if n.endswith('stats.result.json') and 'metrics' in d]
    restart,=[d for n,d in docs.items() if n.endswith('native.result.json') and d['item']['mode']=='restore']
    ref=docs['aa-r1/00-native.result.json']
    assert restart['endpoint']==ref['endpoint'] and restart['environment']==ref['environment']
    assert restart['saves'][0]['snapshot']==ref['saves'][-1]['snapshot']
    cases=[]
    for i in range(12):
        a=docs[f'aa-r1/{i:02d}-native.result.json']
        assert len(a['graph'])==99
        L=16
        total=T(0)
        linear=T(0)
        for name,shape in a['graph'].items():
            size=T(shape).prod()
            total+=size
            if len(shape)==2 and 'wte' not in name:linear+=size
        assert total==76394880
        x=T(a['rows'])[20:]
        length=x[:,1].sum()
        matrix_ops=linear*6+12*384*L*1024
        small=33*(13*384+4)+16*(13*1536+16*384)+12*16*(9*1024+1)+384+5*50304+2
        cases.append(t.stack([length*(matrix_ops+small),T(a['elapsed']),x[:,3].sum(),x[:,5].sum(),x[:,4].sum()]))
    ops,wall,train,save,v=t.stack(cases).T
    assert (ops.sum()/decision['useful_total']-1).abs()<1e-14
    checks={}
    for key,timer in zip(['trainer','common','all'],[train,train+save,wall]):
        m=decision['metrics'][key]
        assert (ops/timer/835500000000000-T(m['by_session'])).abs().max()<1e-13
        rates={}
        for i,item in enumerate(decision['roles']):
            rates.setdefault(item['parent'],{})[item['label']]=timer[i]
        log=t.stack([x['A'].log()-x['B'].log() for x in rates.values()])
        err=log.std()/T(6).sqrt()*2.015048373333
        assert abs((log.mean()-err).exp()-m['paired']['lower'])<1e-9
        checks[key]=check_power(m['paired'])
    return dict(recovery=True,common_hash=restart['endpoint'],MFU=True,power_max_abs=checks,planning=design(),
         prices=price(decision))

def design():
    # Fixed candidate; uniform upper bound on SD, in nats. No model outcomes.
    scenarios=[]
    for sigma in (.003,.006,.009,.012):
        for k in (3,16):
            g=T(.0008)
            s=T(sigma)
            l=g/(2*s*s+g*g)
            bound=(1+(l*s).square()/2)*(1-l*g+l*l*(s*s+g*g)/2)
            n=((T(2*k/.04).log()+T(4/.15).log())/(-bound.log())).ceil()
            assert bound<1
            scenarios.append(dict(sigma=sigma,k=k,lam=float(l),per_family=float(bound),sufficient=int(n)))
    p=T([.028,1/37])
    return dict(necessity=t.stack([p,T(.05)/(1-p)**64,(T(.05/.8).log()/(1-p).log()).ceil()],1).tolist(),
         sufficient=scenarios)
def price(m):
    # Measured Reference pair span; distinct planning assumptions declared in design.
    rate=T(4.162962962962963)
    sec=T(m['span'])/3120
    pair=T(m['pair_hours'])
    n=T(m['metrics']['all']['paired']['balanced_pairs'])
    arms=T([6,24,48])
    replay=T([20,120])
    teacher=1.5*arms[:,None]*(45+sec*(replay[None,:]+12))*rate/3600
    return dict(hour=float(rate),all_in_step=float(sec),pair_cost=float(pair*rate),
       pairs_equal_cost=(pair*n*rate).tolist(),pairs_plus_25pct_and_closure=((1.25*pair*n+1.5)*rate).tolist(),
       teacher_parents_by_replay=teacher.tolist(),closure90=float(rate*1.5))
