from readback26 import *
def run(item):
    m=receipt('main');width=receipt('width')
    order=m['order'];ix=[order.index(k) for k in ('SAE','cold20','seed1','seed2','warm1','warm20')]
    rounds=[];cases=[];summary=[];allwins=[];strict=[];win=[];q=[];present=[];drop=[];byarm=[]
    for k in item['refs']:
        if k.startswith('w') and k!='width':
            for w in receipt(k)['windows']:
                if w['start'] not in m['windows']:continue
                for i,r in enumerate(w['traces']):
                    days=w['rows'][i::2]
                    support=T(r['visits'],t.bool)
                    scores=T([a['scores'] for a in days])/1e7
                    rounds.append(scores)
                    present.append(support)
                    converged=[]
                    for a in days:
                        val=T(a['timing']['curve'])[:,:,1]
                        converged.append((val[-1]<1)&((val[-2:]/val[-3:-1]-1).abs()<.02).all(0))
                    keep=t.stack(converged).all(0)
                    tp=T(r['hits'],I)[ix,:,0]
                    fp=T(r['hits'],I)[ix,:,1]
                    actual=T(r['switches'],I)
                    for j in range(3):
                        if keep[0] and actual[j]>0 and tp[0,j]>tp[1,j]:
                            cases.append(dict(start=w['start'],layer=days[0]['l'],task=j,stable=keep,events=actual[j],tp=tp[:,j],fp=fp[:,j]))
                    strict.append(keep)
                    # Independent stored outcome recomputation per family. Each sibling has weight one half.
                    par=T(r['reg'])/1e7
                    z=(scores[:,T([order.index(k) for k in r['pair']],I),:,12]*support[:,None]).sum(0)
                    drop.append((par.sum(2)/256-z).abs().amax())
                    byarm.append([T(a['timing']['quality']['ce']) for a in days])
    z=t.cat(rounds);ok=t.cat(present)
    score=z[...,12]
    # Count all winners, including ties. Roundoff limited by public precision.
    def winners(names):
        allix=T([order.index(k) for k in names],I)
        v=score[:,allix]
        hit=(v==v.amin(1,keepdim=True))&ok[:,None]
        return {k:h for k,h in zip(names,hit.sum(0))}
    comp=[k for k in order if k not in ('coin','prefix','shuffled','doseNorm')]
    current=[k for k in comp if k!='lastEdit']
    means=t.stack([z[ok[:,j],:,j].mean(0) for j in range(3)],1)
    assert (means-T(m['scores'])).abs().amax()<1e-8
    # Endpoint-only wider dictionary sensitivity on calibration-qualified anchors.
    rows=width['rows']
    gate=t.stack([T(receipt(k)['windows'][0]['rows'][i]['eligible'],t.bool) for k in ['w0','w1','w2'] for i in (0,1)])
    scores=T([[d['regret'] for d in r['SAE']] for r in rows])
    mse=T([[d['mse'] for d in r['SAE']] for r in rows])
    clock=T([[d['fit'][-1] for d in r['SAE']] for r in rows])
    notes={}
    for key in ('f32','f16','bf16'):
        data=T([r['sketch'][key] for r in rows])
        notes[key]=t.stack([data[gate[:,j],:,j].mean(0) for j in range(3)],1)
    agg=t.stack([scores[gate[:,j],:,:,j].mean(0) for j in range(3)],-1)
    sg=t.stack([mse[gate[:,j],:,:,j].mean(0) for j in range(3)],-1)
    ce=t.cat([t.stack(row) for row in byarm])
    recovered=(1-ce[:,:3]/ce[:,3:4])
    res=[]
    for j in range(3):
        valid=(ce[:,3,j]>.001)&ok[:,j]
        res.append(dict(n=valid.sum(),mean=recovered[valid,:,j].mean(),ratio=1-ce[valid,0,j].sum()/ce[valid,3,j].sum()))
    return dict(strict=cases,strictNumber=t.stack(strict).sum(0),check=t.stack(drop).max(),recovered=res,
        wins=winners(comp),current=winners(current),readout=winners([k for k in current if k!='hybrid']),
        width=dict(ids=[[x['width'],x['k']] for x in rows[0]['SAE']],prices=clock.sum(0),qualified=gate.sum(0),action=agg[:,::2].mean(1),
            raw=agg[:,1::2].mean(1),mse=sg.mean(1),direction=notes,order=width['order']),
        counts=ok.sum(0)*256,trials=ok.sum()*256,orig=ok.numel()*256,delay=T(m['schedules']['dense']['brief']).sum(),
        balanced=T(m['budget']['matched']['relative']),passRegret=(T(m['budget']['matched']['relative'])>.05),
        passHybrid=(T(m['hybrid']['relative'])>.05),within=T(m['frozenDelta']).abs()<=.0005)
