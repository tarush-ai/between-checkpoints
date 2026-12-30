"""Independent comparisons against the public DC26 state tables. No history or model grant."""
from readback26 import *
def run(item):
    m=receipt('settled');order=m['order']
    singles=[i for i,k in enumerate(order) if k not in ('hybrid','coin','shuffled','prefix','lastEdit','doseNorm')]
    arms=['SAE','cold20','warm1','warm20','seed1','seed2','epoch1','jacobian','hybrid','nativePair','lastEdit']
    codes=T([order.index(k) for k in arms],I)
    tasks=['copy','retrieval','language']
    cases=[];flips=[];agreements=[];scores=[];status=[];switches=[];examples=[];ensembles=[];competent=[];temporal=[]
    n_dec=[];n_use=[]
    for name in item['refs']:
        if not name.startswith('w'):continue
        for w in receipt(name)['windows']:
            if w['start'] not in m['windows']:continue
            for i,r in enumerate(w['traces']):
                days=w['rows'][i::2]
                ok=T(r['visits'],t.bool)
                allz=T([a['scores'] for a in days])/1e7
                scores.append(allz[...,12]);status.append(ok)
                d=T(r['onset'],I);u=T(r['utilityOnset'],I)
                n_dec.append(d);n_use.append(u)
                lead=(d<99)&(u>0)&(u<99)&(u-d>=2)
                for j,k in lead.nonzero().tolist():
                    cases.append([w['start'],days[0]['l'],order[j],tasks[k],d[j,k],u[k]])
                for A,B in [('residual','frozenProbe'),('tuned','frozenTuned'),('J0','frozenJ0'),('J1','frozenJ1'),('J2','frozenJ2'),('J3','frozenJ3'),('J0','J2'),('J1','J3')]:
                    av,bv=d[order.index(A)],d[order.index(B)]
                    for ix,jx in ((0,1),(0,2),(1,2)):
                        if not ((t.stack([av[ix],av[jx],bv[ix],bv[jx]])>0)&(t.stack([av[ix],av[jx],bv[ix],bv[jx]])<99)).all():continue
                        before=av[ix]-av[jx];after=bv[ix]-bv[jx]
                        if before*after<0 and (before-after).abs()>=2:
                            flips.append([w['start'],days[0]['l'],A,B,tasks[ix],tasks[jx],av,bv,d[order.index('shuffled')]])
                cv=[];strict=[]
                for day in days:
                    v=T(day['timing']['curve'])[:,:,1]
                    cv.append((v[-1]<1)&((v[-1]-v[-2]).abs()<.02*v[-2]))
                    strict.append((v[-1]<1)&(v[-3:].diff(dim=0).abs()<.02*v[-3:-1]).all(0))
                stable=t.stack(cv).all(0)
                ev=T(r['switches'],I)
                counts=T(r['hits'],I)[codes]
                switches.append(ev);agreements.append(counts)
                competent.append(stable);ensembles.append(t.stack(strict).all(0))
                if ((counts[0,:,0]>counts[1,:,0])&stable[0]).any():
                    examples.append(dict(start=w['start'],l=days[0]['l'],events=ev,TP=counts[:,:,0],FP=counts[:,:,1],converged=stable))
                finite=T([x['oracle_s'] for x in days])
                observer=T([x['timing']['time']['nativePair']+x['timing']['time']['writeLens'] for x in days])
                premium=T([x['common'][0]+x['common'][1] for x in days])
                # Inclusive paired-action acquisition cost on this reference path. Exclude equal replay from both.
                for label,schedule in r['schedules'].items():
                    ix=T(schedule['indices'],I)
                    price=(finite+premium)[ix].sum()
                    fee=(observer+premium+finite).sum() if label in ('activity','lagged') else T(0)
                    temporal.append([label,w['start'],days[0]['l'],price,fee,schedule['brief'],schedule['true']])
    assert len(cases)==m['onsets']['leads']
    assert len(flips)==sum(x[1] for x in m['onsets']['swap'].values())
    counts=t.stack(agreements);eligible=t.stack(competent)
    v=t.cat(scores);g=t.cat(status)
    z=t.stack([v[g[:,j],:,j].mean(0) for j in range(3)],1)
    assert (z-T(m['scores'])[:,:,12]).abs().max()<1e-8
    error=t.stack(switches).sum(0)-counts[...,0].sum(0)
    assert t.equal(error,T(m['miss'],I)[codes])
    allwins=((v==v.amin(1,True))&g[:,None]).sum(0)
    assert t.equal(eligible[:,0].sum(),T(m['SAE']['complete'],I))
    schedules={}
    for label in m['schedules']:
        lines=[r for r in temporal if r[0]==label]
        schedules[label]=dict(inspection=t.stack([r[3] for r in lines]).sum(),screen=t.stack([r[4] for r in lines]).sum(),
              brief=T([r[5] for r in lines],I).sum(),exact=T([r[6] for r in lines],I).sum())
    assert schedules['dense']['exact']==T(m['resolved'],I).sum()
    d=t.stack(n_dec);u=t.stack(n_use)
    s=t.stack(switches)
    active=(s>0)&eligible[:,0,None]
    n=(counts[:,0,:,0]>counts[:,1,:,0])&active
    strict=t.stack(ensembles)
    return dict(arms=arms,TP=counts[:,:,:,0].sum(0),FP=counts[:,:,:,1].sum(0),events=s.sum(0),examples=examples,
      strictWindows=strict.sum(0),strictSupport=((s>0)&strict[:,0,None]).sum(),strictPositive=(n&strict[:,0,None]).sum(),strictAll=(n&strict.all(1)[:,None]).sum(),
      eligible=active.sum(),gains=n.sum(),triple=(n&eligible.all(1)[:,None]).sum(),allwins=allwins,order=order,
      schedules=schedules,leads=cases,swaps=flips,interior_leads=((d>0)&(u[:,None]<99)&(u[:,None]-d>=2)).sum(),
      supported=T(m['support'],I).sum(),exact=T(m['exact'],I).sum(),resolved=T(m['resolved'],I).sum(),
      summary=T(m['support'],I)*256)
