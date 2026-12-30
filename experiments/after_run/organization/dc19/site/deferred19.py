"""Fresh-process replay of an unexpected fixed-panel history, plus save joins."""
import torch as t
from format19 import asbytes,sha,view,panel
from metrics18 import T,summary
def measure(s,cfg,meta):
    import historical as h
    from diagnostic18 import material
    from bench18 import tick,advance
    from format19 import mask_data
    assert cfg['parent']==4320 and cfg['steps']==20
    tr=s.tr
    begin=tick()
    fixed,r=material(tr)
    assert r==0
    eligible=mask_data(h)[7]
    trace=[];times=[]
    for k in range(4321,4341):
        a=tick()
        b,p=h.data(k)
        assert t.equal(tr.get_labels(b)!=-100,p[:,:-1])
        loss=advance(tr,b)
        h.check.verify(tr,s.records[str(k)],b,loss)
        b=tick()
        fields=fixed.forward()[0]
        x=t.cat([fields['N'],fields['D'][:96],fields['C'],fields['key'],fields['evidence'].flatten(0,1)])
        tile=x[:,7].clone()
        tile[:,~eligible]=0.
        trace.append(tile)
        times.append([b-a,tick()-b])
        if k%5==0:print('REPLAY',k,flush=True)
    x=t.stack(trace).reshape(20,240,96,16).permute(2,0,1,3).contiguous()
    assert sha(asbytes(x))==cfg['expected']
    return dict(arm='deferred',item=cfg,endpoint=h.ref.state(tr),elapsed_s=tick()-begin,
        timing=[summary(a) for a in T(times).T],layer=7,products=x.numel(),eligible=int(eligible.sum()))
def join(access,fields,mask,cfg,docs):
    from jobs19 import load,clock
    import json
    rows,=access.values()
    doc=docs[next(iter(access))]
    assert doc['arm']=='p2'
    k=27120
    snapshot,=[s for s in doc['saves'] if s['step']==k]
    assert snapshot['tier']=='full' and snapshot['bytes']==916738976
    lookup={r[0]:r for r in rows}
    started=clock()
    result=[]
    for j in (k-1,k,k+1):
        z=load(lookup[j])
        get=lambda n:view(z,fields[n])
        h=asbytes(get('header'))
        header=json.loads(h[4:4+int.from_bytes(h[:4],'little')])
        assert header['step']==header['post']==j and header['pre']==j-1 and header['mode']=='P5'
        assert (get('T512')[384:483]==31).all()
        assert (get('slots')[:,0,0]==t.arange(96,device='cuda')+(j-1)*96).all()
        u=get('slots')[:,0,2]
        assert t.equal(u>>30,t.ones_like(u)) and t.equal((u>>14)&4095,get('M').sum(1))
        assert t.equal(get('M').any(1).long(),(u>>26)&15)
        valid=get('M').bool().any(1)
        assert t.isfinite(get('F')[valid][:,mask]).all()
        assert t.isfinite(get('E')[valid][:,mask]).all()
        assert t.isfinite(get('natural_edit')).all() and t.isfinite(get('copy_edit')).all()
        p=panel(z,fields)
        assert p[:,mask].isfinite().all() and not p[:,~mask].view(t.int32).any()
        result.append([j,int(valid.sum()),int(get('M').sum())])
    return dict(snapshot=snapshot['snapshot'],dates=result,seconds=clock()-started)
