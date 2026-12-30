"""Paired DC24 estimands and prospective capacity. All statistics on CUDA."""
import torch as t,os,hashlib,json
from metrics18 import T,ledger,summary
from calibrate24 import controls
from wire23 import fields
def readall(grant):
    docs={}
    for tag,(fd,pin) in grant.items():
        b=os.pread(fd,os.fstat(fd).st_size,0)
        assert hashlib.sha256(b).hexdigest()==pin
        docs[tag]=json.loads(b)
    return docs
def run(item,grant):
    docs=readall(grant)
    def auxiliary(mode):
        one,=[d for k,d in docs.items() if k.endswith('stats.result.json') and docs[k.replace('.result','')]['item']['mode']==mode]
        return one
    rate=4.162962962962962
    blocks=[];total=0;witness=0;allstates=0;proofs=0
    store=[]
    for key,d in sorted(docs.items()):
        if not key.endswith('-native.result.json'):continue
        receipt=docs[key.replace('.result','')]
        c=d['item'];tr=c['arm'];k=c['parent'];n=c['steps']
        assert c==receipt['item'] and receipt['exit']==0 and d['executed']==n
        seq=T(d['rows']);v=seq[c['warm']:]
        assert len(seq)==n and len(v)>0
        assert (seq[:,0]==t.arange(k+1,k+n+1,device='cuda')).all() and seq.isfinite().all()
        if tr!='U':
            assert d['component_test']['exact_all']==n
            allstates+=n
        total+=n;witness+=len(d['proof'])
        if c['observer']=='p2':assert d['axis_canary'] and len(d['records'])==n
        if c['tag']=='audit':
            for f in d['field_tests']:
                assert set(f)==set(fields(1)) and not T(list(f.values())).any()
                proofs+=1
        packets=d.get('packets',{})
        if packets:
            assert packets['backlog']==0 and packets['watermark']==k+n
            assert len(packets['rows'])==n-c.get('publish_from',0)
            assert all(p['size']==51394784 for p in packets['rows'])
        sec=T(d['wall_s']);work=196608*len(v);proc=T(receipt['end'])-receipt['start']
        timing=v[:,[2,3,6,7]].sum(0)
        flops=ledger(v[:,1])[1].sum()
        r=dict(source=key,tag=c['tag'],parent=k,line=tr,on=c['observer']=='p2',steps=n,warm=c['warm'],measured=len(v),packed=work,valid=int(v[:,1].sum()),
            seconds=float(sec),ms=float(sec*1000/len(v)),tps=float(work/sec),valid_tps=float(v[:,1].sum()/sec),mfu=float(flops/sec/835.5e12),
            hours_B=float(1.e9*sec/work/3600),usd_B=float(1.e9*sec/work/3600*rate),
            inner_tps=float(work/timing[0]),inner_s=float(timing[0]),checks_s=float(timing[1]),arm_s=float(timing[2]),post_s=float(timing[3]),
            input_s=d['stage_s'],setup_s=d['observer_setup_s'],drain_s=d['drain_s'],child_s=float(proc),cold_tps=float(196608*n/proc),
            peak=d['peak'],reserved=d['reserved'],peak_MiB=receipt['sampled_MiB'],p99_s=float(t.quantile(v[:,8],.99)),
            packet_bytes=sum(r['size'] for r in packets.get('rows',[])),high=packets.get('depth',0),wait=packets.get('wait',0),
            ack_tail=max((r['age'] for r in packets.get('rows',[])),default=0),stalls=len(packets.get('stalls',[])),
            last_receipt_s=packets['rows'][-1]['age'] if packets else None,
            temperature_max=float(T([float(s.split(',')[2]) for _,s in receipt['samples']]).max()),
            loss=float(seq[:,4].mean()),gradient_max=float(seq[:,9].max()),clip_min=float(seq[:,10].min()),movement_max=float(seq[:,11].max()),
            exact_steps=d['component_test']['exact_all'],bank=d['bank']['seals'],endpoint=d['endpoint'])
        blocks.append(r);store.append((r,d))
    def get(tag,line,age,on):
        (r,d),=[q for q in store if (q[0]['tag'],q[0]['line'],q[0]['parent'],q[0]['on'])==(tag,line,age,on)]
        return r,d
    cal=auxiliary('calibrate')
    assert cal==controls([d for r,d in store])
    durable=[5520,24960]
    compare=[];means={};drift=[];effect=[]
    for age in durable:
        strict=[get('service',a,age,on)[1] for a in ('D','combined') for on in (False,True)]
        for f in ('parent','endpoint','proof','bank'):assert all(d[f]==strict[0][f] for d in strict)
        assert strict[1]['records']==strict[3]['records']
        assert [p['digest'] for p in strict[1]['packets']['rows']]==[p['digest'] for p in strict[3]['packets']['rows']]
        effect.append(strict[0]['wall_s']/strict[3]['wall_s'])
    for line in ['U','D','combined']:
        rows=[]
        for k in durable:
            a,b=[get('service',line,k,x) for x in (False,True)]
            r,u=a;s,v=b
            assert u['bank']==v['bank']==get('service','D',k,False)[1]['bank']
            assert u['parent']==v['parent']==get('service','D',k,False)[1]['parent']
            assert s['packet_bytes']==4*51394784 and r['packet_bytes']==0
            z=T([r['seconds'],s['seconds']])
            ratio=z[0]/z[1]
            rows.append(z)
            compare.append(dict(line=line,parent=k,bare=r['tps'],p2=s['tps'],retained=float(ratio),
             floors=[bool(ratio>=a) for a in [.85,.90,.95,.99]],added_ms=float((z[1]-z[0])*1000/3),
             mfu_points=float((T(s['mfu'])-r['mfu'])*100),inner_retained=float(T(s['inner_tps'])/r['inner_tps']),
             cold_retained=float(T(s['cold_tps'])/r['cold_tps']),order='AB' if r['source']<s['source'] else 'BA'))
        z=t.stack(rows)
        ratio=z[:,0]/z[:,1]
        means[line]=dict(pooled=(6*196608/z.sum(0)).tolist(),geomean=float(ratio.log().mean().exp()),
          added=float((z[:,1]-z[:,0]).mean()*1000/3),range=[float(ratio.min()),float(ratio.max())],
          ms=(z.sum(0)*1000/6).tolist(),hours_B=(1e9*z.sum(0)/(3600*6*196608)).tolist(),
          log_t90_descriptive=(ratio.log().mean()+T([-1,1])*6.313751515*ratio.log().std()/T(2).sqrt()).exp().tolist())
    for k in (5520,8160,10800,17280,24960,27360):
        tag='service' if k in durable else 'numeric'
        a,b=[get(tag,'U',k,x)[1] for x in (False,True)]
        assert a['bank']==b['bank'] and a['parent']==b['parent']
        A,B=T([a['rows'],b['rows']])
        diff=B[:,[4,9,10,11]]-A[:,[4,9,10,11]]
        drift.append(dict(parent=k,mode=tag,delta=float(diff[:,0].mean()),bare=float(A[:,4].mean()),observed=float(B[:,4].mean()),
             max_abs=diff.abs().amax(0).tolist(),clip_cross=int(((A[:,10]<1)!=(B[:,10]<1)).sum()),identical=a['endpoint']==b['endpoint']))
    deltas=T([z['delta'] for z in drift])
    av=deltas.mean();width=deltas.std()*2.015048373/t.sqrt(T(6))
    bound=T(cal['tolerance'])
    verdict=lambda b:'YES' if bool(b) else 'NO'
    equiv='YES' if av.abs()+width<=bound else 'NO' if av.abs()-width>bound else 'OPEN'
    rel=T(means['U']['added'])-means['D']['added'];den=T(means['D']['added']).abs()
    comp03=verdict(rel.abs()>=.10*den) if den>cal['floor_ms'] else 'OPEN'
    ef=T(effect)
    e=ef.log().mean().exp()
    g=auxiliary('gap');cold=auxiliary('custody')
    assert cold['verified']==27 and cold['terminal_admitted'] and not g['terminal_admitted'] and g['missing']==[13939]
    pressure=get('pressure','D',13920,True)[1]
    restarted=get('cold','D',13940,True)[1]
    assert pressure['verified_snapshot']['image']==restarted['parent_sha']==cold['terminal']==g['terminal']
    assert pressure['endpoint']==restarted['parent']
    assert pressure['packets']['stalls'] and all(pressure['packets']['faults'].values())
    assert proofs==12 and len(compare)==6
    facts=dict(total=total,strict=allstates,witness=witness,samples=proofs,field_count=len(fields(1)),compared_bytes=proofs*51394784,
        pressure=pressure['packets']['stalls'],calibration=cal,drift=drift,mean_loss_delta=float(av),loss_limits=[float(av-width),float(av+width)],band=float(bound),
        split_loss=[float(deltas[[0,4]].mean()),float(deltas[[1,2,3,5]].mean())],
        difference_ms=float(rel),relative=float(rel.abs()/den),optimized_vs_D=effect,optimized_geomean=float(e),means=means,
        horizons=T([r['floors'] for r in compare]).sum(0).tolist(),peak=max(r['peak'] for r in blocks),
        disk=sum(r['packet_bytes'] for r in blocks),index=auxiliary('challenge')['economics'])
    attempts={k:d for k,d in docs.items() if not k.endswith('.result.json')}
    failed=[k for k,v in attempts.items() if v['exit']!=v['expected']]
    facts['reliability']=dict(attempts=len(attempts),failed=failed,completed=len(attempts)-len(failed),
        bounded_and_restarted=True,verified_packets=cold['verified'])
    cards={'01':'OPEN','02':'OPEN','03':comp03,'04':'YES','05':equiv,'06':'OPEN','07':verdict(min(z['retained'] for z in compare)>=.90),
            '08':verdict(facts['index']['wins']),'09':verdict(not failed),'10':'NO'}
    finite={'01':verdict(means['U']['geomean']>=.99),'02':verdict(means['D']['geomean']>=.99),'05':verdict(av.abs()<=bound),'06':verdict(e>1.)}
    from capacity24 import capacity
    facts['price']=capacity(means,blocks)
    gains=[]
    for age in durable:
        a,b=[get('service','D',age,on)[0] for on in (False,True)]
        c,d=[get('service','combined',age,on)[0] for on in (False,True)]
        gains.append([c['tps']/a['tps'],d['tps']/b['tps'],d['tps']/a['tps']])
    facts['trainer']=dict(order=['O0/D0','O1/D1','O1/D0'],pairs=gains,geomean=T(gains).log().mean(0).exp().tolist(),
        relative_retention=float(T(means['U']['geomean'])/means['D']['geomean']))
    facts['tails']={name:T([d[key] for d in rows]).amax(0).tolist() for name,key,rows in
        [('bare','largest_abs_step',[u for u in cal['aa'] if u['arm']=='U']),('instrumented','max_abs',drift)]}
    facts['sensitivity']=dict(mean_leave_one_out=((deltas.sum()-deltas)/5).tolist(),
        max_pair=float(deltas.abs().max()),inside=int((deltas.abs()<=bound).sum()),clip_changes=sum(a['clip_cross'] for a in drift))
    facts['service_peaks']={n:max(u[n] for u in blocks if u['tag']=='service') for n in ['peak','reserved','peak_MiB','temperature_max','high','stalls']}
    facts['cold_start_seconds']=float(T(get('cold','D',13940,True)[0]['child_s'])-restarted['wall_s'])
    return dict(cards=cards,finite=finite,blocks=blocks,facts=facts,comparisons=compare)
