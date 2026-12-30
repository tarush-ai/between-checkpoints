"""Report budgets and controls from the same matched launch receipts."""
import os,json,hashlib,torch as t
from metrics18 import T,summary
def expand(facts,allrows,grant,group,role):
    def read(key):
        fd,digest=grant[key]
        buf=os.pread(fd,os.fstat(fd).st_size,0)
        assert hashlib.sha256(buf).hexdigest()==digest
        return json.loads(buf)
    receipt={k:read(k.replace('.result.','.')) for k in grant if '.result.' in k}
    stress=T([[float(q) for q in s.split(',')] for r in receipt.values() for t0,s in r['samples']])
    facts['host_bounds']=dict(peak_MiB=int(T([r['sampled_MiB'] for r in receipt.values()]).max()),samples=len(stress),
       columns=['sm_MHz','memory_MHz','temp_C','power_W'],max=stress.amax(0).tolist(),min=stress.amin(0).tolist())
    facts['execution']=dict(blocks=len(allrows),paired_service_steps=sum(r['steps'] for r,a in group('service')),
        state_steps=sum(a['component_test']['exact_all'] for r,a in allrows),witness_steps=sum(len(a['proof']) for r,a in allrows),
        canonical=sum(r['steps'] for r,a in group('tap') if a['item']['proof']),masked=sum(len(a['records']) for r,a in allrows))
    for row,a in allrows:
        info=receipt[row['source']]
        row['child_s']=info['end']-info['start']
        row['cohort_shared']='arms' in info['item']
        row['input_s']=a['stage_s']
        seq=T(a['rows'])[row['warm']:]
        row.update(enqueue_s=float(seq[:,6].sum()),post_s=float(seq[:,7].sum()),growth_bytes=row['reserved']-row['device_bytes'],
             verified_valid_tps=float(seq[:,1].sum()/row['seconds']),cold_packed_tps=None if row['cohort_shared'] else float(T(row['steps']*196608)/row['child_s']))
        row['warm_wall_s']=float(T(a['rows'])[:row['warm'],8].sum())
        if a.get('packets'):row['high_bytes']=a['packets']['outstanding']
    facts['fresh_legacy']=[]
    for p in (4320,13920,20400):
        byname={r['name']:r for r,a in group('resident') if r['parent']==p}
        cols=['bare','noop','event','eager','p2','0-0','1-0']
        facts['fresh_legacy'].append(dict(parent=p,names=cols,
            trainer=[byname[k]['trainer_s'] for k in cols],outer=[byname[k]['seconds'] for k in cols]))
    facts['cold_service']={}
    for arm in ('D','combined'):
        records=[]
        for key in ['bare','p2','1-0']:
            z=[row for row,q in group('service') if row['arm']==arm and row['name']==key]
            assert len(z)==3 and all(not q['cohort_shared'] for q in z)
            proc=T([q['child_s'] for q in z]).sum()
            totals=T([[q[k] for k in ('trainer_s','enqueue_s','post_s','verify_s','seconds','warm_wall_s','input_s','setup_s','drain')] for q in z]).sum(0)
            records.append(dict(key=key,seconds=float(proc),cold_tps=float(24*196608/proc),timings=totals.tolist()))
        facts['cold_service'][arm]=records
    for p in (6720,15840,26160):
        bank=[q for r,q in group('service') if r['parent']==p]
        assert len(bank)==6
        for field in ('parent','endpoint','proof','bank'):assert all(q[field]==bank[0][field] for q in bank)
        hashes=[[v['digest'] for v in q['packets']['rows']] for q in bank if q.get('packets')]
        assert len(hashes)==4 and all(a==hashes[0] for a in hashes)
    facts['cross_line']=True
    facts['ring_detail']=[r for a in role('ring') for r in a['ring']]
    facts['total_panel_delay']=dict(snapshot_ms=summary(1000*T([x[1] for a in role('delay') for x in a['snapshot_times']])),
                                work_ms=summary(T([x[2] for a in role('delay') for x in a['snapshot_times']])))
    facts['contractions']=[dict(layer=x['layer'],half=x['half'],**x['contraction']) for q in role('numerics') for x in q['trials']]
    facts['optimizer_order']=[r['changed'] for a in role('optimizer') for r in a['optimizer']]
    facts['service_gains_pct']=(T([r['gain'] for r in facts['comparisons']])*100).tolist()
    facts['fixed_scheduling']=dict(dev_order=['0-0','1-0','1-1','2-0','2-1','4-0','4-1'],
        serial_age_best=int((T(facts['held_s']).argmin(1)==0).sum()),held_best=T(facts['held_s']).argmin(1).tolist(),
        dev_elapsed=T(facts['placement_s']).sum(0).tolist())
    import wire23
    warm=sum(r['warm'] for r,a in allrows if r['slot'])
    measure=sum(r['n'] for r,a in allrows if r['slot'])
    fields=wire23.fields(1)
    counts=T([[f['bytes']] for f in fields.values()])*T([[warm,measure,warm+measure]])
    assert int(counts[:,-1].sum())==sum(row['packet_bytes'] for row,a in allrows)
    facts['field_ledger']=[dict(name=n,**spec,warmups=warm,measured=measure,warm_bytes=int(z[0]),
         measured_bytes=int(z[1]),total_bytes=int(z[2])) for (n,spec),z in zip(fields.items(),counts.tolist())]
    facts['storage']=dict(bytes_per_packet=wire23.OBS,warmups=warm,measurements=measure,
          totals=counts.sum(0).tolist(),restart=group('save')[0][1]['full'],
          two_slots=2*wire23.OBS,four_slots=4*wire23.OBS,minimum_260_observations=int(T(260)*wire23.OBS))
    facts['descriptive']={}
    for arm in ('D','combined'):
        z=[v for v in facts['comparisons'] if v['arm']==arm]
        added=T([v['added_ms'] for v in z]).mean(0)
        diff=T([v['mfu_points'] for v in z]).mean(0)
        facts['descriptive'][arm]=dict(mean_added_ms=added.tolist(),mfu_delta=diff.tolist(),
          rates_percent=(100*T(facts['ratio_'+arm])).tolist())
