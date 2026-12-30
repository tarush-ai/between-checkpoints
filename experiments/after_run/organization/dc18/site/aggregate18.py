"""Aggregate post-hoc sign audit and measured component pricing on device."""
import torch as t
from metrics18 import T

def run(docs):
    a=[x for n,x in docs.items() if x.get('arm')=='numeric']
    assert len(a)==3 and {x['item']['parent'] for x in a}=={4320,14400,25920}
    names=a[0]['columns']
    assert all(x['columns']==names and x['endpoint']==x['item']['endpoint'] for x in a)
    counts=T([x['by_step'] for x in a])
    sums=counts.sum((0,1))
    pilot,=[x for x in docs.values() if 'metrics' in x]
    profile,=[x for x in docs.values() if 'arms' in x]
    z=profile['arms']['p5']
    timer=lambda k:T(z['intervals'][k]['event']['mean'])
    panel=sum(timer(a) for a in ['clean','edit1','edit2','edit3','edit4','edit5'])
    mean=lambda key:T(profile['arms'][key]['timers']['total']['mean'])
    bare=mean('bare')
    p5=mean('p5')
    micro=profile['micro'][0]
    cost=lambda name:T(micro['timing'][name]['wall']['mean'])
    n=T(pilot['metrics']['all']['seconds_per_step'])
    hour=T(4.162962962962963)
    pair=T(pilot['pair_hours'])
    def block_time(v):return T([6,12])*pair*(1+v)/2
    def plan(v):return ((block_time(v)*1.25+1.5)*hour).tolist()
    return dict(counts=dict(zip(names,sums.long().tolist())),fraction=dict(zip(names,(sums/sums[0]).tolist())),
        panel_ms=float(panel),added_ms=float(p5-bare),permissible_ms=float(1000*n*(1/.99-1)),
        p5_diagnostic_MBs=float(T(51394784)/1e3/p5),speedup=float(cost('paired_eager')/cost('paired_triton')),
        isolated_copy_fraction=float(cost('d2h')/(p5-bare)),paired_recovery_ms=float(cost('sequential')-cost('parallel')),
        reuse_ms=float(T(1000)*micro['full_staging']['allocate_s']/240),
        equal_price=plan(1),P5_proxy_price=plan(p5/bare),pair_s=T(pilot['pair_hours']*3600).item())
