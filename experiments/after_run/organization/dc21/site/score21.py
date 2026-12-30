"""First scorer. GPU-resident arithmetic on immutable receipts."""
import torch as t, os,json,hashlib
from metrics18 import T,ledger,quant
def load_receipts(grant):
    out={}
    for k,(f,pin) in grant.items():
        raw=os.pread(f,os.fstat(f).st_size,0)
        assert hashlib.sha256(raw).hexdigest()==pin
        out[k]=json.loads(raw)
    return out
def ratios(logs):
    assert len(logs)==6
    def interval(z,critical):
        m=z.mean();half=z.std()*critical/(len(z)**.5)
        return t.stack([m.exp(),(m-half).exp(),(m+half).exp()]).tolist()
    return dict(geometric_ci=interval(logs,2.570581835636),age_ci=interval(logs.reshape(3,2).mean(1),4.30265272975),
                log_sd=float(logs.std()),ratios=logs.exp().tolist())
def truth(value):
    return 'YES' if value else 'NO'
def run(item,grant):
    docs=load_receipts(grant)
    results={k:v for k,v in docs.items() if k.endswith('.result.json')}
    def group(mode):
        return [(k,v) for k,v in sorted(results.items()) if v['item']['mode']==mode]
    gen,=group('init')
    g=gen[1]
    assert len(g['names'])==len(set(g['names']))==len(g['differences'])==99
    assert g['wrong']>0 and g['elements']==76394880
    inp={}
    audits=[]
    for key,d in results.items():
        if 'bank' not in d:continue
        b=d['bank']
        k=d['item']['parent']
        n=d['item']['steps'] or 80
        assert len(b['rows'])==n==b['wrong_rejected']
        x=T(b['rows'])
        assert (x[:,0]==T(range(k+1,k+n+1))).all()
        assert ((x[:,1]<=96)&(x[:,1]>0)&(x[:,1]*2047==x[:,2])).all()
        for step,nrow,valid in b['rows']:
            assert inp.setdefault(step,[nrow,valid])==[nrow,valid]
        if d['item']['mode']=='bench':audits.append(d['bank']['seals'])
    assert len(inp)==200 and len(set(audits))==3
    z=T(list(inp.values()))
    support=dict(tensors=int((T(g['differences'])==0).sum()),wrong=g['wrong'],steps=len(inp),rows=96*len(inp),
                 packed=196608*len(inp),valid=int(z[:,1].sum()),excluded=int((96-z[:,0]).sum()))
    reps=[v for _,v in group('repeat')]
    assert len(reps)==3
    def unique(k):return len({v[k] for v in reps})
    repeat={k:unique(k) for k in ['q','k','v','out','dout','dq','dk','dv','parent','endpoint']}
    assert all(repeat[k]==1 for k in ['q','k','v','out','dout','parent'])
    repeat['loss_states']=len({float(v['rows'][0][7]).hex() for v in reps})
    for field in ['pre','post','model']:
        assert all(len(v[field])==99 and v[field].keys()==reps[0][field].keys() for v in reps)
        a=[k for k in reps[0][field] if len({v[field][k] for v in reps})>1]
        repeat[field]=dict(different=len(a),first=a[0] if a else None,pins=[v[field][a[0]] for v in reps] if a else [])
    smoke=[v for _,v in group('smoke')]
    assert len(smoke)==4 and len({d['parent'] for d in smoke})==1
    assert {(d['item']['line'],d['item']['tap']) for d in smoke}=={(i,j) for i in 'DU' for j in (True,False)}
    for key in ['loss','advance','step','optimizer','labels','boot','native']:
        assert len({v['provenance'][key] for v in smoke})==1
    for v in smoke:
        p=v['provenance']
        assert p['fa_deterministic']==p['framework']==p['lr_tape']==(v['item']['line']=='D')
        assert v.get('calls',[])==([2]*16 if v['item']['tap'] else [])
    assert smoke[0]['endpoint']==smoke[-1]['endpoint']
    raw=[]; closes=[]; line_order=[]
    aged=group('bench')
    assert len(aged)==12
    for i,(key,d) in enumerate(aged):
        c=d['item'];k=c['parent'];line=c['line']
        assert k==[3360,11520,21840][i//4] and c['slot']==i%4 and c['steps']==60 and c['warm']==20
        assert line=='UDDUDUUDUDDU'[i] and len(d['rows'])==60
        assert d['provenance']==next(x['provenance'] for x in smoke if x['item']['line']==line)
        assert d['parent']==aged[4*(i//4)][1]['parent'] and d['bank']==aged[4*(i//4)][1]['bank']
        if i%4>=2 and line=='D':assert d['endpoint']==aged[4*(i//4)+3-i%4][1]['endpoint']
        assert [r['step'] for r in d['saves']]==[k+20,k+40,k+60]
        assert all(r['bytes']==305579520 for r in d['saves'])
        sup=docs[key.replace('.result','')]
        assert sup['exit']==0 and sup['item']==c
        a=T(d['rows']);assert t.isfinite(a).all()
        assert (a[:,0]==T(range(k+1,k+61))).all()
        assert (a[:,1]==T(d['bank']['rows'])[:,2]).all()
        measured=a[20:]
        assert (measured[:,3]>0).all()
        assert measured[:,6].sum()<=d['elapsed']+.001
        child=T(sup['end'])-T(sup['start'])
        num,useful,padded=ledger(measured[:,1])
        total=useful.sum()
        cold=ledger(a[:,1])[1].sum()
        packed=T(40*196608)
        valid=measured[:,1].sum()
        load,train,verify,save,wall=measured[:,2:7].sum(0)
        times=t.stack([train,train+load,train+load+save,T(d['elapsed']),child])
        assert (times.diff()>0).all()
        rates=packed/times
        rates[-1]*=1.5
        mfu=100*total/(835.5e12*times)
        mfu[-1]*=cold/total
        # Time-weighted additive estimate of cold bootstrap/stop at the child boundary.
        fixed=child-a[:,6].sum()
        assert fixed>0
        info=dict(key=key,parent=k,line=line,slot=c['slot'],packed=int(packed),valid=int(valid),terms=num,flops=float(total),
               executed_shape=float(padded.sum()),seconds=times.tolist(),packed_s=rates.tolist(),mfu=mfu.tolist(),
               peak=d['peak'],reserved=d['reserved'],weighted_valid_rate=float(valid/times[3]),
               train_quantiles=quant(measured[:,3]),service_quantiles=quant(measured[:,6]),check=float(verify),
               save=float(save),outside_steps=float(fixed),changed=d['changed_elements'])
        raw.append(info)
        line_order.append(line)
        closes.append(t.cat([times[:4],mfu[:4],fixed[None],rates[:4],measured[:,1].sum()[None]]))
    A=t.stack(closes)
    U=A[[0,3,5,6,8,11]];D=A[[1,2,4,7,9,10]]
    breaks=[v['endpoint'] for _,v in aged if v['item']['parent']==3360 and v['item']['line']=='D']
    restart,=group('restart')
    root=restart[1]
    assert root['parent']==breaks[0]==breaks[1] and root['parent_sha']==aged[1][1]['full']['snapshot']
    assert root['changed_elements']==0 and root['rows'][-1][0]==3440
    clocks=['trainer','local_load','with_weights','drained']
    contrasts={}
    for i,name in enumerate(clocks):
        contrasts[name]=dict(**ratios((D[:,i]/U[:,i]).log()),
            ms_U_minus_D=((U[:,i]-D[:,i])*25).tolist(),mfu_U_minus_D=(U[:,i+4]-D[:,i+4]).tolist())
    lines={}
    for name,v in [('U',U),('D',D)]:
        rates=v[:,9:13]
        ratios_aa=(rates[1::2]/rates[::2]).log()
        spread=ratios_aa.abs().exp()-1
        rate=T(6*40*196608)/v[:,:4].sum(0)
        times=v[:,0:4]/40
        # Linear projection, two weights per 40 steps. Include one process bootstrap/stop.
        hours=(times*29042+v[:,8:9])/3600
        u=hours.reshape(3,2,4).mean(1)
        err=u.std(0)*4.30265272975/(3**.5)
        lines[name]=dict(aa_log_sd=ratios_aa.std(0).tolist(),spread=spread.tolist(),aa_max=spread.amax(0).tolist(),
           packed_s=rate.tolist(),mfu=(100*T([x['flops'] for x in raw if x['line']==name]).sum()/(835.5e12*v[:,:4].sum(0))).tolist(),
           projection_h=hours.mean(0).tolist(),range_h=[hours.amin(0).tolist(),hours.amax(0).tolist()],
           age_t_h=[(u.mean(0)-err).tolist(),(u.mean(0)+err).tolist()],fixed_s=float(v[:,8].mean()),valid=int(v[:,-1].sum()))
    extra=[]
    for key,d in group('extra'):
        k=d['item']['parent'];b=[y for x,y in aged if y['item']['parent']==k]
        assert d['parent']==b[0]['parent'] and d['bank']==b[0]['bank']
        assert d['provenance']['fa_deterministic'] and not d['provenance']['framework']
        x=T(d['rows'])
        strict=T(next(z for z in b if z['item']['line']=='D')['rows'])
        rate=T(40*196608)/x[20:,3].sum()
        extra.append(dict(k=k,rate=float(rate),vs_D=float(rate/T([r['packed_s'][0] for r in raw if r['parent']==k and r['line']=='D']).mean()),
                  loss_diffs=int((x[:,7]!=strict[:,7]).sum()),lr_diffs=int((x[:,8]!=strict[:,8]).sum()),
                  changed=d['changed_elements']))
    trace={d['item']['line']:d['trace'] for key,d in group('profile')}
    assert len(extra)==3 and set(trace)=={'D','U'}
    thresholds=(T(29042*196608)/T([5760,7200]))
    def bill(mode):
        xs=group(mode)
        processes=[docs[key.replace('.result','')] for key,d in xs]
        seconds=(T([d['end'] for d in processes])-T([d['start'] for d in processes])).sum()
        return dict(children=len(xs),process_seconds=float(seconds),device_lease=float(seconds*T(4.162962962962962)/3600))
    budget={m:bill(m) for m in set(d['item']['mode'] for d in results.values())}
    scope={}
    for code in ['D','U']:
        entries=[r for k,r in aged if r['item']['line']==code]
        y=T([e['rows'] for e in entries])[:,20:,:]
        warm=T([e['rows'] for e in entries])[:,:20,:]
        scope[code]=dict(warm_train_s=float(warm[:,:,3].sum()),measured_train_s=float(y[:,:,3].sum()),load_s=float(y[:,:,2].sum()),
             check_s=float(y[:,:,4].sum()),write_s=float(y[:,:,5].sum()),slow_step=float(y[:,:,6].max()),p99=quant(y[:,:,6])[3],
             allocated_GB=float(T([e['peak'] for e in entries]).max()/1e9),reserved_GB=float(T([e['reserved'] for e in entries]).max()/1e9),
             anchors_changed=[e['changed_elements'] for e in entries],snapshot_s=quant(T([w['elapsed'] for e in entries for w in e['saves'][1:]])),
             whole_child_packed_s=float(T(6*60*196608)/T([z['seconds'][4] for z in raw if z['line']==code]).sum()),
             whole_child_mfu=float(ledger(T([e['rows'] for e in entries])[:,:,1])[1].sum()/T([z['seconds'][4] for z in raw if z['line']==code]).sum()/8.355e12))
    prior=T([v['item']['steps'] for v in results.values()]).sum()
    # Editorial coordinates for a shared scale. Zero origin with 2.5 px per 1k packed/s.
    figures={code:(T(v['packed_s'])*.0025).tolist() for code,v in lines.items()}
    figures['paired']=(t.stack([U[:,9],D[:,9]],1)*.0025).tolist()
    figures['projected_ms']=[(v[:,0]*25).tolist() for v in [U,D]]
    figures['ms_differences']=[float((U[:,i]-D[:,i]).mean()*25) for i in range(4)]
    components=[]
    for key,v in group('components'):
        p=v['item']['parent']
        control,=[a for _,a in group('extra') if a['item']['parent']==p]
        assert v['parent']==control['parent'] and v['bank']==control['bank']
        test=v['component_test']
        bad=T(test['mismatches'])
        assert bad.shape==(60,8)
        comp=dict(k=p,total=60,exact=test['exact_all'],numerical=test['exact_numerical'],
             different=dict(zip(test['columns'],test['steps_with_difference'])),
             delta_from_clean=int((T(v['rows'])[:,7]!=T(control['rows'])[:,7]).sum()),
             equal_joined=v['endpoint']==control['endpoint'],changed=v['changed_elements'])
        components.append(comp)
    assert len(components)==3
    rng=[]
    for name,v in group('rng'):
        z=v['component_test'];p=v['item']['parent']
        prior_run,=[r for k,r in group('components') if r['item']['parent']==p]
        assert prior_run['parent']==v['parent'] and v['bank']['rows']==prior_run['bank']['rows'][:12]
        assert z['columns']==prior_run['component_test']['columns']
        assert v['filename_calls']>0 and v['provenance']==prior_run['provenance']
        rng.append(dict(parent=p,calls=v['filename_calls'],all=z['exact_all'],numerical=z['exact_numerical'],
            diff=dict(zip(z['columns'],z['steps_with_difference'])),python_before=int(T(prior_run['component_test']['mismatches'])[:12,z['columns'].index('rng/python')].sum())))
    assert len(rng)==3
    return dict(rng=rng,components=components,figure=figures,scope=scope,cost=budget,steps=int(prior),support=support,witness=repeat,raw=raw,clocks=clocks,contrasts=contrasts,lines=lines,trace=trace,extra=extra,
        thresholds=thresholds.tolist(),stable={k:truth(v['aa_max'][0]<.03) for k,v in lines.items()},
        rate_goal=[truth(lines['U']['packed_s'][0]>=x) for x in thresholds],
        faster=truth(contrasts['trainer']['geometric_ci'][0]>=1.05))
