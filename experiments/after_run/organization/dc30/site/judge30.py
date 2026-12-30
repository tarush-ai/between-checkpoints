from score30 import *
def run(item):
    data=[receipt('p'+str(k)) for k in keys]
    rows=[];cases=[];bad=[];disp=[];cal=[]
    for k,r in zip(keys,data):
        assert r['parent']==k and len(r['train'])==20 and len(r['rows'])==16 and r['positions']==48
        assert len(r['displacement'])==6
        for l,v in enumerate(r['rows']):
            assert v['n']==1470+(l==8) and v['l']==l
            valid(l,T(v['high'],I))
            rows.append(v)
        for j,v in enumerate(r['displacement']):
            assert v['nstep']==k+j+1 and v['sampled']>0
            disp.append([v[n] for n in ['n','eligible','sampled','motion','sign','valid','dose']])
        a,b,c=r['route']['rows']
        assert a['state']==b['state']==c['state']==r['first'] and a['gradients']==b['gradients']==c['gradients']==99
        assert a['clip']==b['clip']==c['clip']
        record=T(c['log'])
        assert (record[:,11]>0).all() and not record[:,1].any()
        bad.append(record[:,11])
        trial=r['trial']
        if not trial['pool']:continue
        s=T(trial['scores']);m=T(trial['meta']);assert not s[:2].any()
        d=(s[2]-s[3])@T([.5,-.5])
        assert (d-T(trial['reciprocal'])).abs().max()<1e-14
        own=s[[2,3],0,[0,1]]
        good=(own>.001).all()&(d[0]>.001)
        assert good.item()==trial['passed']
        spread=T(trial['spill'])[2:4] if trial['same_n'] else None
        effect=t.stack([s[2],s[3]])
        aligned=t.stack([effect[0,:,0],effect[1,:,1]],1)
        off=t.stack([effect[0,:,1],effect[1,:,0]],1)
        decoy=s[5:7].abs().amax(2)
        lead=t.stack([own.amin(),*d])
        cases.append(dict(k=k,n=trial['pool'],own=own,reciprocal=d,aligned=aligned,off=off,pass_source=good,
             frozen_diff=(s[7:]-s[2:4]).abs().max(),clipped=(m[:,1]!=1).sum(),
             dose=m[2:7,4],decoy=decoy,spill=spread,unrelated=T(trial['other_abs'])[2:4],guard=trial['fpmax']))
        cal.append(lead)
    def col(name):return T([r[name] for r in rows])
    a,b=col('times').T
    def both(key):return t.maximum(col(key),T([r['second'][key] for r in rows])).max()
    gram=dict(tests=len(rows)*6,positions=col('n').sum()*48,per_group=col('n').sum()*6,top=col('top').sum()*6,
        raw_bad=col('mismatch').sum(),unresolved=col('unresolved').sum(),near=col('recheck').sum(),gap=col('gap').min(),
        oracle=col('oracle').max(),relative=col('maxerr').max(),radial=col('radial').max(),identity=both('identity'),
        same=both('same'),finite=both('finite'),per_operation=t.stack([a.sum(),b.sum()]),timing_ratio=quant(b/a),
        agreement=col('exposure_hit').sum()/col('top').sum(),coupling=quant(col('coupling')),partial=quant(col('partial')),
        coupling_by_age=col('partial').view(8,16).mean(1))
    m=T(disp)
    return dict(gram=gram,route=dict(parents=len(data),rejections=t.stack(bad).numel(),min_bad=t.stack(bad).min()),
         contact=dict(pools=T([r['trial']['pool'] for r in data]),tested=len(cases),
           passes=t.stack([z['pass_source'] for z in cases]).sum(),calibration=t.stack(cal),cases=cases,
           meets=(t.stack(cal)>.001).sum(0),document=0,flow=T([r['trial']['flow'] for r in data]).sum(0)),
         observations=dict(batches=len(disp),min_batch=m[:,2].min(),totals=m.sum(0),dose=quant(m[:,6]),level=quant(m[:,3]),eligible=quant(m[:,1])))
