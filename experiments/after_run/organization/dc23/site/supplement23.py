"""Additional finite comparisons. Device code for projections and derived statistics."""
import torch as t
from metrics18 import T
def enrich(facts,group,role,same):
    repaired,=role('repaired')
    b=repaired['optimizer']
    assert len(b)==3
    facts['repair']=dict(changes=T([list(x['changed'].values()) for x in b]).sum(0).tolist(),
        order=list(b[0]['changed']),seconds=(T([[x['ref_ms'],x['group_ms']] for x in b]).sum((0,2))/1000).tolist())
    precision,=role('precision')
    stress=precision['gate_stress']
    changes=T(stress['changes'])
    speed=T(stress['plain']).sum()/T(stress['fused']).sum()
    facts['D132']=dict(change_by_case=changes.sum(1).tolist(),changed=int(changes.sum()),n=3*stress['n'],speed=float(speed))
    facts['D135']=precision['precision']
    extra=group('background')
    same(extra)
    base=extra[0][0]
    rows=[]
    for q,a in extra:
        assert a['packets']['backlog']==0 and q['depth']<=2
        assert [r['digest'] for r in a['packets']['rows']]==[r['digest'] for r in extra[0][1]['packets']['rows']]
        rows.append(dict(dose=a['item']['analysis'],time=q['seconds'],overhead=float(T(q['seconds'])/base['seconds']-1),
            queries=len(a['background']),depth=q['depth'],wait=q['wait']))
    assert [q['queries'] for q in rows]==[0,4,8]
    facts['D143']=rows
    # Counterfactual burst price. Use observed publication times only, no remote operation.
    saved,=[a for r,a in group('save')]
    normal=group('copy')[1][1]
    t0=T([p['age'] for p in normal['packets']['rows']]).median()
    full=T(saved['full']['elapsed'])
    cadence=T(normal['wall_s'])/6
    ts=t.arange(8,device='cuda',dtype=t.float64)*cadence
    rates=[]
    for slots in (1,2):
        for slow in (1,4):
            submit=[];done=[];shift=ts[0].clone()
            for i,arrival in enumerate(ts):
                start=arrival+shift
                if i>=slots:
                    extra=(done[-slots]-start).clamp_min(0)
                    start=start+extra;shift=shift+extra
                submit.append(start)
                cost=slow*(t0+(full if i in (2,3) else 0))
                done.append((start if i==0 else t.maximum(start,done[-1]))+cost)
            rates.append(dict(slots=slots,slow=slow,stall=float(shift),drain=float(done[-1]-ts[-1]-shift)))
    facts['D144_model']=dict(snapshot_s=float(full),packet_s=float(t0),interval_s=float(cadence),pressure=rates)
    facts['peer_model']=dict(Bps=float(51394784/cadence),raw_Bps=float(9663676416/cadence),
        scope='one additional copy at observed cadence, no topology or speed claim')
    facts['integrated']=[]
    for k in [4320,13920,20400]:
        bank=[(r,a) for r,a in group('integration') if r['parent']==k]
        assert len(bank)==3
        bank.sort(key=lambda x:(x[1]['item']['repair'],x[1]['item']['graph23']))
        base=bank[0][1]
        elapsed=T([a['wall_s'] for _,a in bank])
        setup=T([a['observer_setup_s'] for _,a in bank])
        facts['integrated'].append(dict(parent=k,elapsed=elapsed.tolist(),gain=(elapsed[0]/elapsed-1).tolist(),setup=setup.tolist(),
            parity=[all(a[d]==base[d] for d in ('records','endpoint','proof','bank')) for _,a in bank],
            all_in_gain=((elapsed[0]+setup[0])/(elapsed+setup)-1).tolist()))
    def decision(x):return 'YES' if bool(x) else 'NO'
    losses=T([facts['D135'][k]['changed'] for k in ('8','12','16','32')])
    assert not losses[3].any() and (losses[:3,:,0].sum(1)>0).all()
    facts['original']=dict(D132=decision(not changes.any() and speed>1),D135='NO',
                          D143=decision((T([v['overhead'] for v in rows[1:]])<=.01).any()))
    facts['D135_sign_by_code']=losses[:,:,0].sum(1).tolist()
    facts['integrated_total_gain']={}
    for k in ('elapsed','setup'):
        seq=T([v[k] for v in facts['integrated']])
        facts['integrated_total_gain'][k]=seq.sum(0).tolist()
        if k=='elapsed':facts['integrated_total_gain']['gain']=(seq[:,0].sum()/seq.sum(0)-1).tolist()
    # The matrix has one serial configuration and six concurrent ones.
    winners=[]
    for a in role('matrix'):
        m=a['trials']
        assert len(m)==84
        for j in range(0,len(m),7):
            part=m[j:j+7]
            assert part[0]['streams']==0 and all(row['phase']==part[0]['phase'] and row['field']==part[0]['field'] for row in part)
            winner=part[int(T([row['J'] for row in part]).argmin())]
            winners.append({k:winner[k] for k in ('phase','field','shape','streams','lag','saving','J')})
    facts['cell_best']=winners
    facts['serial_first']=int((T([v['streams'] for v in winners])==0).sum())
    facts['matrix_peak']=int(T([v['peak'] for a in role('matrix') for v in a['trials']]).amax())
    facts['held_sums']=T(facts['held_s']).sum(0).tolist()
    facts['delay_sums']=T(facts['delay_s']).sum(0).tolist()
    facts['copy_saving']=float(1-T(facts['copy_s'][1])/facts['copy_s'][0])
    facts['copy_publication']=[]
    for r,a in group('copy'):
        facts['copy_publication'].append(dict(depth=r['depth'],stall=r['wait'],drain=r['drain'],
            medians={k:float(T([p[k] for p in a['packets']['rows']]).median())
                for k in ('copy_ms','hash_s','write_s','verify_s','age')}))
    facts['overview']={}
    for job in ('resident','held','service','copy','integration','diagnostics'):
        z=group(job)
        facts['overview'][job]=dict(steps=sum(r['steps'] for r,_ in z),max_allocated=int(T([r['device_bytes'] for r,_ in z]).amax()),
            max_reserved=int(T([r['reserved'] for r,_ in z]).amax()),valid=sum(r['valid'] for r,_ in z),packed=sum(r['packed'] for r,_ in z))
    facts['service']={}
    for trainer in ('D','combined'):
        s=[]
        for leg in ('bare','p2','selected'):
            bank=[(r,a) for r,a in group('service') if r['arm']==trainer and
                  (r['name']==leg or (leg=='selected' and r['name'] not in ('bare','p2')))]
            assert len(bank)==3
            cols=['seconds','trainer_s','packed','valid','verify_s','drain','packet_bytes']
            z=T([[r[c] for c in cols] for r,a in bank]).sum(0)
            sec,inner,packed,valid,check,drain,payload=z
            useful=(T([r['useful_mfu']*r['seconds'] for r,a in bank]).sum()/sec)
            s.append(dict(name=bank[0][0]['name'],seconds=float(sec),trainer=float(inner),tps=float(packed/sec),inner_tps=float(packed/inner),
                          valid_tps=float(valid/sec),usdm=float(sec*4.162962962962962/3600*1e9/packed),mfu=float(useful),payload=int(payload),
                          verified=float(check),drain=float(drain),setup_s=float(T([r['setup_s'] for r,a in bank]).sum())))
        facts['service'][trainer]=s
    facts['totals']=dict(training=sum(r['steps'] for job in ('canary','tap','resident','diagnostics','delay','precision','guardproof',
        'repaired','held','copy','save','restartpair','service','background','integration') for r,a in group(job)))
    facts['graph_vs_prefix_gain']=float(T(facts['graph_seconds'][1])/T(facts['graph_seconds'][2:]).sum()-1)
    facts['delayed_gain']=float(T(facts['delay_sums'][0])/facts['delay_sums'][1]-1)
    facts['magnitude']=T([[x[k] for k in ('accepted','wrong','abstain')] for x in facts['top_magnitude']]).sum(0).tolist()
    facts['projection_summary']={k:float(T([r[k] for r in facts['projection']]).mean()) for k in ('solo_ms','batched_ms','serial_fence','batched_fence')}
