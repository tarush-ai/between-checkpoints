"""Independent arithmetic and boundary checks on terminal, immutable receipts."""
from common11 import *
def run(item):
    records={k:h.doc('proof'+k) for k in item['proof']}
    tests=[]
    for k,r in records.items():
        if 'challenge' not in r:continue
        c=r['challenge']
        assert c['after_fallback']==0 and c['code_bytes']==46*1536
        assert c['true_pos']<=min(c['pred'],c['reversals'])
        z=T(r['guard'])
        assert z.shape==(32,14)
        g=t.cat([z.sum(0).reshape(1,-1),z.amax(0).reshape(1,-1)])
        trials=r.get('trial')
        if trials:
            d=T(trials['scores'])
            assert (d[:2]==0).all()
            assert (d[7:]==d[2:4]).all()
            t0=.5*(d[2,:,0]+d[3,:,1]-d[3,:,0]-d[2,:,1])
            assert t.allclose(t0,T(trials['reciprocal']),atol=1e-14,rtol=0)
            assert sorted(trials['order'])==list(range(9))
        raw=[c[n] for n in ['n','pred','reversals','true_pos','cert_rev','abstain','raw_errors','fp32_errors','errors','mid_errors','endpoint_errors']]
        tests.append((r['parent'],T(raw),g[0],g[1],T(c['delta']),T(c['matched']) if 'matched' in c else None,
            T(c['schedules']) if 'schedules' in c else None,T(r['prefix'])))
    assert len(tests)==8
    totals=t.stack([r[1] for r in tests])
    assert t.equal(totals[:,1],T([a['predict'] for k in ['forecasta','forecastb'] for a in records[k]['calls']]))
    guards=t.stack([r[2] for r in tests])
    gw=t.stack([r[3] for r in tests])
    duration=t.stack([r[-1] for r in tests])
    schedules=t.stack([r[6] for r in tests if r[6] is not None]).sum(0)
    delta=t.stack([r[4] for r in tests])
    matched=t.stack([r[5] for r in tests if r[5] is not None])
    # Recompute P1 against exactly the same roster, checking both denominators.
    pred=prior('forecast')
    ind=prior('usea')['cases']+prior('useb')['cases']
    assert [r['k'] for r in ind]==pred['starts']
    errors=[]
    for a,b in zip(ind,pred['p'].split([len(q['delta']) for q in ind])):
        truth=a['delta'].sum(2)/64
        errors.append(t.stack([(v-truth).abs().sum(0)/len(v) for v in b.unbind(1)]))
    a=t.stack(errors).mean(0)
    assert (a-T(records['judgment']['mae'][0])).abs().amax()<1e-12
    alternative=a[:-1].amin(0)
    D=records['blind']['layers']
    for row in D:
        assert row['all']['choice'][0]==.5
        assert abs(row['all']['effect'][5][2])<.0001
    # Independent declared row checks and limits.
    for q in ['laws','large']:
        for row in records[q]['rows']:
            assert row['N']==200000
            assert row['passed']==(row['lower']>=.95 and row['upper']<=.05 and row['power_lower']>=.8)
    assert records['triple']['all_pairs']==0
    assert T(records['round']['gap'])[-1].max()<.0002
    # Normalized out-of-time agreement, rotation and absolute finite changes.
    panel=prior('cotangent')['pairs']
    data=panel.flatten(3)
    g=data[:,0];y=data[:,1,0]
    mask=g[:,0].sign()!=g[:,1].sign()
    status=t.stack([(g[:,j].sign()==y.sign()).double().mean() for j in range(5)])
    label=t.stack([(g[:,j].sign()[mask]==y.sign()[mask]).double().mean() for j in range(5)])
    rot=data[:,3,0]
    u=rot.median()
    byrot=t.stack([((g[:,0].sign()==y.sign())[sl]).double().mean() for sl in [rot<=u,rot>u]])
    scale=[]
    for width,states,whole in [(33792,29901,1495),(36864,38157,1907)]:
        scale.append(T([width*whole*46,width*states*64*4,width*19*4*(528 if width==33792 else 768),width*states*240*4]))
    return dict(sum=totals.sum(0),follow=totals[2:].sum(0),schedules=schedules,guard=guards.sum(0),worst=gw.amax(0),
       prefixes=duration.mean(0),times=duration[:,-1],delta=delta.mean(1),matched=matched.mean(1),
       gain=1-a[-1]/alternative,label=status,disagreement=label,divided=mask.sum(),rotation=byrot,scale=t.stack(scale),trials=len(tests)),None
