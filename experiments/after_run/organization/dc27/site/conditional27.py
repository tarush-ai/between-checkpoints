"""Finite conditional bank. Never pool with the primary."""
from project27 import *
def run(item):
    panels=[]
    calendar=[]
    for k in item['windows']:
        name='s'+str(k)
        row=receipt(name)['science']
        assert row['k']==k
        p=prior(name)['fixed']
        assert p.shape==(2,1536,46) and p.dtype==t.uint8
        panels+=row['panels']
        calendar.append(row['panels'][0]['calendar'])
    assert len(panels)==48 and len(set(x['seed'] for x in panels))==48
    n=T([x['clusters'] for x in panels],I).reshape(3,16,10,32).sum((1,3))
    arms={};eligible=T([x['clean'] for x in panels],I).amin((1,2))>=24
    for tag in panels[0]['n']:
        data=T([x['n'][tag] for x in panels],I)
        arms[tag]=data.sum(0)
        if tag=='0_20_0_0':assert t.equal(data.reshape(3,16,5,-1).sum(1)[:,0,5:9],n[:,:4])
    comp=n.sum(0)
    delta=(comp[1]-comp[2:4]).double()/comp[0].clamp_min(1)
    cal=T([y['ok'] for y in calendar],t.bool)
    hold=[v for x in panels if 'factors' in x for v in x['factors']['rows']]
    assert len(hold)==96
    good=T([r['clean'] for r in hold],t.bool)
    onset=T([r['onset'] for r in hold],t.bool).any(1)
    hit=good&onset
    rm=T([r['removed'] for r in hold],t.bool)
    rp=T([r['recovered'] for r in hold],t.bool)
    factors=dict(clean=good.sum(),onset=onset.sum(),qualified=hit.sum(),
            necessary=rm[hit].sum(0),reciprocal=rp[hit].sum(0),both=(rm&rp)[hit].sum(0))
    return dict(all=comp,by_parent=n,delta=delta,enough=comp[0]>=50,better=(delta>.05).all(),
            factors=factors,
            checked=eligible.sum(),eligible=T([x['candidates'] for x in panels],I).sum(0),draws=T([x['draw'] for x in panels],I).sum(0),
            arms=arms,matched=T([x['dose'] for x in panels]).max(),sham=T([x['parity'] for x in panels]).max(),
            full=T([x['full'] for x in panels]).amax(),qualified=cal,
            challenges={key:T([x['n'][key] for x in calendar],I)[cal].sum(0) for key in calendar[0]['n']},
            unconditional={key:T([x['n'][key] for x in calendar],I).sum(0) for key in calendar[0]['n']})
