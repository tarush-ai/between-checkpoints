"""Finite paired outcomes on sealed summaries. CUDA only. No clock pooling across trainers."""
import torch as t
from select23 import load
from metrics18 import T,ledger,summary
def blocks(artifacts):
    rows=[]
    for key,a in sorted(artifacts.items()):
        for i,r in enumerate(a.get('group',[a])):
            c=r['item']
            assert r['component_test']['exact_all']==c['steps']
            assert len(r['rows'])==c['steps']
            if r['records']:
                assert r['axis_canary'] and len(r['records'])==c['steps']
            v=T(r['rows'])[c['warm']:]
            elapsed=T(r['wall_s'])
            tokens=len(v)*196608
            useful=ledger(v[:,1])[1].sum()
            step=v[:,8]
            train=v[:,2].sum()
            packets=r.get('packets',{})
            row=dict(source=key,ordinal=i,job=key.split('/')[0],parent=c['parent'],arm=c['arm'],name=c['observer'],
                steps=c['steps'],warm=c['warm'],n=len(v),slot=c.get('slots',0),blocking=c.get('blocking',False),stress=c.get('stress',False),
                seconds=float(elapsed),tps=float(tokens/elapsed),trainer_s=float(train),trainer_tps=float(tokens/train),
                valid=int(v[:,1].sum()),packed=tokens,useful_mfu=float(useful/(835.5e12*elapsed)),drain=r['drain_s'],
                device_bytes=r['peak'],reserved=r['reserved'],p99=float(t.quantile(step,.99)),verify_s=float(v[:,3].sum()),
                setup_s=r['observer_setup_s'],verify_inputs=r['bank']['seals'],endpoint=r['endpoint'],
                depth=packets.get('depth',0),wait=packets.get('wait',0),backlog=packets.get('backlog',0),
                packet_bytes=sum(p['size'] for p in packets.get('rows',[])),usd_per_billion=float(elapsed*1.e9/tokens*4.162962962962962/3600))
            rows.append((row,r))
    return rows
def run(item,grant):
    docs=load(grant)
    allrows=blocks(docs)
    def group(name):return [(r,a) for r,a in allrows if r['job'].startswith(name+'-')]
    def one(name,obs,parent,arm='D'):
        x,=[(r,a) for r,a in group(name) if r['parent']==parent and r['name']==obs and r['arm']==arm]
        return x
    def role(name):
        return [a for r,a in allrows if r['name']=='test-'+name]
    def decision(ok):return 'YES' if bool(ok) else 'NO'
    def same(pairs):
        for k in ('bank','parent','endpoint','proof'):
            assert all(a[k]==pairs[0][1][k] for r,a in pairs),k
        obs=[a['records'] for r,a in pairs if a['records']]
        assert all(x==obs[0] for x in obs)
    dev=[4320,13920,20400];test=[6720,15840,26160]
    choices=['0-0','1-0','1-1','2-0','2-1','4-0','4-1']
    facts={};cards={}
    same(group('tap'));same(group('canary'))
    for k in dev:same([(r,a) for r,a in group('resident') if r['parent']==k])
    def durations(name,parents,arms,col='seconds'):
        return T([[one(name,obs,k)[0][col] for obs in arms] for k in parents])
    floor=durations('resident',dev,['bare','event','noop'],'trainer_s')
    timing=durations('resident',dev,choices)
    event=floor[:,1]/floor[:,0]-1
    facts['event_overheads']=event.tolist()
    cards['01']=decision((event<.01).all())
    gains=1-timing.sum(0)/timing[:,0].sum()
    facts.update(placement_s=timing.tolist(),savings=gains.tolist())
    cards['06']=decision(gains.max()>=.05)
    num,=role('numerics');trials=num['trials']
    assert len(trials)==6
    act=[r['activation'] for r in trials]+[num['sentinel']]
    change=T([[a['changed'] for a in d['tiled']] for d in act])
    costs=T([[a['ms'] for a in d['tiled']] for d in act[:-1]]).sum((0,2))
    ref=T([d['eager'] for d in act[:-1]]).sum()
    cards['02']=decision(((change.sum((0,2))==0)&(costs<ref)).any())
    facts.update(activation_changes=change.sum(0).tolist(),tile_ms=costs.tolist(),materialized_ms=float(ref))
    e=[r['contraction'] for r in trials]
    facts['legacy_E']=[sum(r[k] for r in e) for k in ('legacy_changes','n')]
    cards['03']=decision(facts['legacy_E'][0]==0)
    counts=T([[r[k] for k in ('sign','threshold','median','top')] for r in e+[num['stress']]]).sum(0)
    guard,=role('guardproof')
    controls=guard['controls']
    facts.update(guards=counts.tolist(),stress=num['stress'],top_control=controls,top_magnitude=guard['trials'])
    assert controls[0]['top']==[1,0,1] and controls[1]['top']==[0,0,1]
    counts=counts+T([[r[k] for k in ('sign','threshold','median','top')] for r in controls]).sum(0)
    cards['04']=decision((counts[:,0]>0).all() and not counts[:,1].any() and not any(a['fallback_wrong'] for a in e+[num['stress']]))
    facts['augmented_guards']=counts.tolist()
    fused=[a['fused'] for a in trials]
    errors=T([[a['output'],a['adjoint'],*a['tap']] for a in fused]).sum(0)
    gain=1-T([a['fused_ms'] for a in fused]).sum()/T([a['concurrent_ms'] for a in fused]).sum()
    facts.update(fused_errors=errors.tolist(),fusion_saving=float(gain))
    cards['07']=decision(not errors.any() and gain>=.05)
    opt,=role('optimizer')
    q=opt['optimizer'];assert len(q)==3
    timing=T([[a['ref_ms'],a['group_ms']] for a in q]).sum((0,2))
    counts=T([list(a['changed'].values()) for a in q]).sum(0)
    facts.update(optimizer_ms=timing.tolist(),optimizer_changes=dict(zip(q[0]['changed'],counts.tolist())))
    cards['05']=decision(not counts.any() and timing[1]<timing[0])
    mat=role('matrix')
    assert len(mat)==3 and len([x for m in mat for x in m['trials']])==252
    facts['projection']=[m['projection'] for m in mat]
    cards['08']='OPEN'
    graph,=role('panel')
    orig,prefix,graph_ms=T(graph['panel_rows'])[:,1:].sum(0)
    setup=T(graph['graph_setup'])
    facts.update(graph_seconds=[float(x) for x in [orig,prefix,graph_ms,setup]],visits=len(graph['panel_rows']))
    assert facts['visits']==240
    cards['09']=decision(graph_ms+setup<t.minimum(orig,prefix))
    delay=durations('delay',dev,['test-serial','test-delay'])
    facts['delay_s']=delay.tolist()
    for k in dev:
        bank=[one('delay',a,k) for a in ['test-serial','test-delay']]
        same(bank)
        assert bank[0][1]['panel_digests']==bank[1][1]['panel_digests']
    cards['10']=decision(graph['stale_rejected']==4 and delay[:,1].sum()<delay[:,0].sum())
    ring=[x for a in role('ring') for x in a['ring']]
    assert sorted(a['steps'] for a in ring)==[7,7,20,20]
    facts['ring']={k:sum(a[k] for a in ring) for k in ('certified','exceptions','n','errors','after','raw','bytes','exception_bytes')}
    cards['11']=decision(all(a['certified']>0 and a['errors']==a['after']==0 for a in ring))
    for p in test:same([(r,a) for r,a in group('held') if r['parent']==p])
    times=durations('held',test,choices+['mixed','heuristic','random'])
    agg=times.sum(0)
    mixed=agg[:7].min()/agg[7]-1
    cards['12']=decision(mixed>=.03)
    facts.update(held_s=times.tolist(),mixed_gain=float(mixed),hindsight=float(times.min(1).values.sum()),best_fixed=choices[int(agg[:7].argmin())])
    facts['held_wins']=int((times[:,:7].min(1).values/times[:,7]>=1.03).sum())
    copies=group('copy')
    same(copies)
    assert len(copies)==4
    for r,a in copies:assert r['backlog']==0 and a['packets']['watermark']==r['parent']+8
    copytime=T([r['seconds'] for r,a in copies])
    facts['copy_s']=copytime.tolist()
    cards['13']=decision(copytime[1]<copytime[0])
    fault=copies[-1][1]['packets']
    facts.update(faults=fault['faults'],stalls=fault['stalls'])
    resumed,continuous=[a for r,a in group('restartpair')]
    saved,=[a for r,a in group('save')]
    identity=resumed['endpoint']==continuous['endpoint'] and saved['records']+resumed['records']==continuous['records'] and resumed['parent_sha']==saved['full']['snapshot']
    cards['14']=decision(identity and len(fault['faults'])==5 and all(fault['faults'].values()) and len(fault['stalls'])>0)
    facts['restarted']=identity
    comparisons=[]
    for arm in ['D','combined']:
        ratios=[]
        for k in test:
            bank=[(r,a) for r,a in group('service') if r['arm']==arm and r['parent']==k]
            assert len(bank)==3
            same(bank)
            br,pr=[one('service',n,k,arm)[0] for n in ['bare','p2']]
            cr,=[r for r,a in bank if r['name'] not in ('bare','p2')]
            assert pr['packet_bytes']==cr['packet_bytes']==8*51394784 and pr['backlog']==cr['backlog']==0
            sec=T([a['seconds'] for a in (br,pr,cr)])
            rr=sec[0]/sec[1:]
            ratios.append([*rr,sec[1]/sec[2]])
            comparisons.append(dict(arm=arm,parent=k,n=cr['n'],winner=cr['name'],tps=[a['tps'] for a in (br,pr,cr)],
                retained=rr.tolist(),added_ms=((sec[1:]-sec[0])*1000/cr['n']).tolist(),mfu_points=[float(100*(T(a['useful_mfu'])-br['useful_mfu'])) for a in (pr,cr)],
                gain=float(sec[1]/sec[2]-1)))
        logs=t.stack([t.stack(x) for x in ratios]).log()
        mean=logs.mean(0);band=2.91998558*logs.std(0)/(3**.5)
        facts['ratio_'+arm]=t.stack([mean.exp(),(mean-band).exp(),(mean+band).exp()]).tolist()
    facts['comparisons']=comparisons
    cards['15']=decision(all(a['gain']>0 for a in comparisons))
    facts['finite_counts']={
        '01':[int((event<.01).sum()),3,'ages below event ceiling'],
        '02':[int(((change.sum((0,2))==0)&(costs<ref)).sum()),3,'qualifying tile shapes'],
        '03':[facts['legacy_E'][0],facts['legacy_E'][1],'mismatched words'],
        '04':[int(T(facts['augmented_guards'])[:,1].sum()),int(T(facts['augmented_guards'])[:,0].sum()),'false certifications across decisions, augmented bank'],
        '05':[int((T([list(a['changed'].values()) for a in q]).sum(1)==0).sum()),3,'byte-exact transitions'],
        '06':[int((gains[1:]>=.05).sum()),6,'nonserial policies crossing pooled saving floor'],
        '07':[int((T([[a['output'],a['adjoint'],*a['tap']] for a in fused]).sum(1)==0).sum()),6,'exact layer-halves'],
        '08':[0,0,'eligible launch implementations'],
        '09':[len(graph['panel_rows']),240,'exact visits'],
        '10':[int((delay[:,1]<delay[:,0]).sum()),3,'paired ages faster, pooled clock decides'],
        '11':[facts['ring']['errors']+facts['ring']['after'],facts['ring']['n'],'wrong accepted or repaired decisions'],
        '12':[facts['held_wins'],3,'held ages over floor against own best fixed, pooled clock decides'],
        '13':[sum(r['backlog']==0 for r,a in copies),4,'fully drained arms, time comparison restricted to two slots'],
        '14':[int(identity)*20,20,'exact restart updates'],
        '15':[int((T([a['gain'] for a in comparisons])>0).sum()),6,'faster service pairs']}
    facts['activation_words_per_shape']=sum(a['words'] for a in act)
    facts['fusion_resources']=[a['resources'] for a in fused]
    facts['matrix_resource_note']='See numerics receipts for compiler metadata. No achieved occupancy counters in timing trials.'
    from supplement23 import enrich
    enrich(facts,group,role,same)
    from details23 import expand
    expand(facts,allrows,grant,group,role)
    return dict(cards=cards,facts=facts,blocks=[a for a,b in allrows],matrix=[x for m in mat for x in m['trials']])
