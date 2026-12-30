"""DC22 GPU scorer. Inputs are only sealed worker receipts."""
import os,json,hashlib
import torch as t
from metrics18 import T,ledger
def records(grant):
    doc={}
    for k,(fd,pin) in grant.items():
        b=os.pread(fd,os.fstat(fd).st_size,0)
        assert hashlib.sha256(b).hexdigest()==pin
        doc[k]=json.loads(b)
    return doc
def delta(d,b):
    assert d['parent']==b['parent'] and d['parent_sha']==b['parent_sha']
    n=min(len(d['bank']['rows']),len(b['bank']['rows']))
    assert d['bank']['rows'][:n]==b['bank']['rows'][:n]
    if len(d['bank']['rows'])==len(b['bank']['rows']):assert d['bank']['seals']==b['bank']['seals']
    x=d['witness'];y=b['witness']
    out={}
    for p in ['pre','post']:
        if p in x and p in y:
            assert set(x[p])==set(y[p]) and len(y[p])==99
            names=[k for k in y[p] if x[p][k]!=y[p][k]]
            out[p]=len(names);out['first_'+p]=names[0] if names else None
    for j in (0,1):
        names=[i for i in range(16) if str(i) in x and str(i) in y and x[str(i)][j]!=y[str(i)][j]]
        out[('activation','adjoint')[j]]=names
    out['metrics']=sum(v!=u for v,u in zip(d['metrics'],b['metrics']))
    return out
def interval(z):
    g=z.log()
    q=g.mean()
    if z.numel()!=3:return [float(q.exp()),None,None]
    w=4.30265272975*g.std()/3**.5
    return [float(q.exp()),float((q-w).exp()),float((q+w).exp())]
def single(key,d,bill):
    c=d['item'];n=c['steps'];w=c['warm']
    z=dict(key=key,parent=c['parent'],arm=c['arm'],mode=c['mode'],steps=n,warm=w,peak=d['peak'],reserved=d['reserved'],
        child=bill['end']-bill['start'],setup=d['install_s'],status=d.get('unsupported','returned'))
    if 'unsupported' in d:return z
    assert d['bank']['wrong_rejected']==n and len(d['metrics'])==n
    v=T(d['bank']['rows'])
    assert t.equal(v[:,0],T(range(c['parent']+1,c['parent']+n+1))) and (v[:,1]*2047==v[:,2]).all()
    r=T(d['rows'])
    f=d['component_test']
    a=T(f['mismatches'])
    assert len(r)==len(a) and (r[:,:2]==v[:len(r),[0,2]]).all()
    assert (r[:,2]>0).all() and t.isfinite(r).all()
    def where(x):
        ix=x.nonzero()
        return None if not len(ix) else int(ix[0,0])+1
    z.update(exact=int((a==0).all(1).sum()),checked=len(a),first_bad=where((a>0).any(1)),first_weight=where(a[:,0]>0),
        first_loss=where(a[:,3]>0),first_moment=where(a[:,1]>0),first_rng=where((a[:,4:]>0).any(1)),
        bad_columns=','.join(k for k,x in zip(f['columns'],f['steps_with_difference']) if x))
    assert z['exact']==f['exact_all']
    if c['mode']!='time':return z
    assert n-w==20
    m=v[w:,2];terms,useful,executed=ledger(m)
    if 'window_s' in d:timer=T(d['window_s'])
    else:
        assert len(r)==n
        timer=r[w:,2].sum()
        z.update(p99_ms=float(t.quantile(r[w:,2],.99)*1000),checks=float(r[w:,3].sum()))
    z.update(seconds=float(timer),packed=196608*(n-w),valid=int(m.sum()),rate=float(196608*(n-w)/timer),latency=float(timer*1000/(n-w)),
        useful=float(useful.sum()),shape=float(executed.sum()),mfu=float(useful.sum()/8.355e12/timer),outer_s=d['wall_s'],
        warmed=tensor_float(r[:w,2].sum()),amortized=float(timer/(n-w)+T(d['install_s'])/240))
    return z
def tensor_float(v):return float(v)
def run(item,grant):
    data=records(grant)
    draws={k:x for k,x in data.items() if k.endswith('.result.json')}
    rows={};samples={};tables={};extra={}
    for k,d in sorted(draws.items()):
        c=d['item']
        b=data[k.replace('.result','')]
        assert b['exit']==0 and b['item']==c
        if 'grouped' in d:
            x=d['grouped']
            assert x['immediate']==[11522] and x['bad']==[1] and x['matched']
            extra['S07']=T(x['times'])[:,2:].mean(0).tolist()
            continue
        row=single(k,d,b)
        rows[k]=row
        if 'operations' in d:
            for name,u in d['operations'].items():
                x=T(u['ms']);pairs=x[:,1].reshape(-1,2)
                assert x.shape==(12,3)
                y=t.where((x[::2,0]==1)[:,None],pairs.flip(1),pairs)
                samples[k+'/'+name]=dict(devices=[float(z) for z in y.mean(0)],gain=interval(y[:,0]/y[:,1]),
                     peaks=[int(x[x[:,0]==v,2].max()) for v in (0,1)],sd=float((y[:,1]-y[:,0]).std()),equal=[e['changed']==0 for e in u['compare']])
        if c['mode']=='time' and 'unsupported' not in d:
            assert c['arm'] not in tables.setdefault(c['parent'],{}),c
            tables[c['parent']][c['arm']]=row
    pairs=[];groups={}
    for k,arms in tables.items():
        if 'D' not in arms:continue
        for a,y in arms.items():
            comparisons=['D']
            if a in ('F','stride','combined'):comparisons+=['U']
            if a=='combined':comparisons.extend(k for k in arms if k.startswith('minus_'))
            if a in ('FW','FC'):comparisons+=['F']
            if a=='window':comparisons+=['fenced']
            if a=='loader':comparisons+=['isolated']
            if a=='reuse':comparisons+=['fresh']
            for ctrl in comparisons:
                if ctrl not in arms:continue
                base=arms[ctrl]
                diff=delta(draws[y['key']],draws[base['key']])
                if ctrl=='D':y.update(diff)
                if a==ctrl:continue
                x=T([[r[v] for v in ('rate','latency','mfu','peak','amortized','seconds','outer_s')] for r in [base,y]])
                pair=dict(parent=k,control=ctrl,arm=a,ratio=float(x[1,0]/x[0,0]),added_ms=float(x[1,1]-x[0,1]),points=float(x[1,2]-x[0,2]),
                    memory_reduction=float(1-x[1,3]/x[0,3]),amortized_gain=float(x[0,4]/x[1,4]),outer_gain=float(x[0,6]/x[1,6]),key=y['key'],ref=base['key'])
                # Include incremental install AND first-four excess beyond routine steps as a sensitivity.
                adj=T([[r['setup'],r['warmed'],r['seconds']] for r in [base,y]])
                complete=(adj[:,0]+adj[:,1]+adj[:,2]*(236/20))/240
                pair['setup240']=float(complete[0]/complete[1])
                pair['control_rate']=base['rate']
                pair['rate']=y['rate']
                pair['control_mfu']=base['mfu']
                pair['mfu']=y['mfu']
                pairs.append(pair)
                key=('held' if k in (3600,12720,23040) else 'dev')+'/'+a+'/'+ctrl
                groups.setdefault(key,[]).append(pair)
    for k,v in list(groups.items()):
        x=T([[r[z] for z in ('ratio','added_ms','points','memory_reduction','amortized_gain')] for r in v])
        groups[k]=dict(n=len(v),setup240=interval(T([r['setup240'] for r in v])),gain=interval(x[:,0]),amortized=interval(x[:,4]),min=float(x[:,0].min()),ms=float(x[:,1].mean()),points=float(x[:,2].mean()),
           median=float(x[:,0].median()),median_reduction=float(x[:,3].median()),ratio=x[:,0].tolist())
    ages=[3360,11520,21840]
    if all({'D','F','U'}<=set(tables.get(k,{})) for k in ages):
        a=T([[tables[k][n]['latency'] for n in ['D','F','U']] for k in ages])
        gap=a[:,0]-a[:,2];flash=a[:,1]-a[:,2]
        extra.update(gaps=gap.tolist(),flash=flash.tolist(),gap_mean=float(gap.mean()),flash_mean=float(flash.mean()),gap_sd=float(gap.std()),flash_sd=float(flash.std()),share=float(flash.mean()/gap.mean()) if gap.mean()>0 else None)
    for k,arms in tables.items():
        for name in arms:
            if name=='D2' and 'D' in arms:assert draws[arms['D']['key']]['endpoint']==draws[arms['D2']['key']]['endpoint']
    for group in groups.values():
        ratios=T(group['ratio'])
        group['latency_change']=float((-ratios.log().mean()).exp()-1)
        group['delta_percent']=float(100*(ratios.log().mean().exp()-1))
        group['peak_reduction_percent']=float(100*T(group['median_reduction']))
        group['gt5']=int((ratios>=1.05).sum())
        group['gt3']=int((ratios>=1.03).sum())
        group['gt2']=int((ratios>=1.02).sum())
        group['plot']=(300+(T(group['gain'][0])-.85)*1000).item()
        if len(ratios)==3:
            group['plot_bounds']=(300+(T(group['gain'][1:])-.85)*1000).tolist()
    extra['equality']={}
    extra['by_arm']={}
    extra['rotary']={}
    extra['counterfactual']={}
    for k,arms in tables.items():
        group='held' if k in (3600,12720,23040) else 'dev'
        for a,row in arms.items():
            extra['by_arm'].setdefault(group+'/'+a,[]).append(row)
            pol=draws[row['key']]['policy']
            if 'rotary_checks' in pol:
                hits=T(pol['rotary_checks'])
                assert list(hits.shape)==[64,2]
                extra['rotary'][row['key']]=hits.sum(0).tolist()
        if 'combined' in arms:
            one,two=sorted(i for i in arms if i.startswith('minus_'))
            dt=T([arms[n]['latency'] for n in ['D',one,two,'combined','U']])
            extra['counterfactual'][str(k)]=dict(names=['D',one,two,'combined','U'],ms=dt.tolist(),
                excess_ms=float(dt[3]-dt[1]-dt[2]+dt[0]),over_U=float(dt[4]/dt[3]))
    for key,ls in list(extra['by_arm'].items()):
        x=T([[v['latency'],v['rate'],v['mfu'],v['peak'],v['outer_s'],v['exact'],v['checked'],v['valid'],v['p99_ms'] if 'p99_ms' in v else 0] for v in ls])
        extra['by_arm'][key]=dict(n=len(ls),mean_ms=float(x[:,0].mean()),geo_rate=float(x[:,1].log().mean().exp()),
            mean_mfu=float(x[:,2].mean()),peak_max=int(x[:,3].max()),outer_mean_ms=float(x[:,4].mean()*50),
            exact=int(x[:,5].sum()),checked=int(x[:,6].sum()),valid=int(x[:,7].sum()),peak_p99=float(x[:,8].max()),
            fastest=float(x[:,1].max()),slowest=float(x[:,1].min()))
    extra['profiles']={}
    extra['fixtures']={}
    proofs={};charges=[]
    for key,d in draws.items():
        c=d['item'];mode=c['mode'];arm=c['arm']
        if 'proof' in d:
            proofs.setdefault(c['parent'],{})[arm]=d
        if 'head' in d and d.get('pre_update_weight'):
            stress=d['stress']
            assert stress['defensive_nan'] and stress['bytes']==48*2047*50304*2
            assert [x[0] for x in stress['runs']]==[13,-17,13,-17] and all(x[1] and x[2] for x in stress['runs'])
            extra['fixtures'][key]=dict(head=d['head'],stress=stress)
        if mode=='trace' and 'removed_ranges' in d['trace']:
            a=d['trace']
            assert a['removed_ranges']>0 and len(d['planes'])==(0 if arm=='tap' else 2)
            hot={}
            for phase,b in d['segments'].items():
                u=T(b)
                hot[phase]=dict(n=len(u),event_ms=float(u[:,0].sum()),live_delta=int(u[:,1].sum()),max_delta=int(u[:,1].max()))
            if d.get('canonical'):assert d['canonical']['match']
            # Self-only full-head copy/fill operators, identified from the size and ancestor.
            paths={}
            for name,n,us,device_us,net in a['cpu']:
                if '50304' not in name or not name.startswith(('aten::copy_ ','aten::fill_ ')):continue
                if not any(z in name for z in ['[48, 2047, 50304]','[48, 2048, 50304]','[98256, 50304]','[98304, 50304]']):continue
                site=('slice_back' if 'slice_backward' in name else 'contiguous' if 'clone' in name else 'other')+('/copy' if name.startswith('aten::copy_') else '/fill')
                paths.setdefault(site,[]).append([n,device_us])
            attribution={p:T(L).sum(0).tolist() for p,L in paths.items()}
            extra['profiles'][key]=dict(arm=arm,head=attribution,kernels=a['events'],phases=hot,union_ms=float(T(a['union_us'])/1000),sync=a['sync'],
                idle_ms=float(T(a['uncovered_us'])/1000),launches=a['launches'],ncu=a['ncu'],absolute=d['rows'][-1])
        if 'rows' in d and d['rows']:
            costs=T(d['rows'])[:,2:4].sum(0)
            if 'window_s' in d:costs[0]+=d['window_s']
            charges.append(costs)
        if mode=='time' and 'unsupported' not in d:
            row=rows[key]
            row['adj_gross']=float(T(row['seconds'])/20*1000)
            row['stage_s']=d['stage_s']
            row['memory_gb']=float(T(row['peak'])/1e9)
            if arm=='metric':assert d['policy']['immediate_faults']==3
            if arm.startswith('m') and arm[1:].isdigit():assert d['policy']['micro']==int(arm[1:])
        if mode=='restart':
            link=c['job']+'/'+c['slot']+'.result.json'
            before=draws[link]
            assert before['endpoint']==d['parent'] and d['parent_sha']==before['full']['snapshot']
            assert d['component_test']['exact_all']==before['component_test']['exact_all']==20
            extra['equality'][key]=dict(recovered=link,post=20,pre=20)
    for parent,by in proofs.items():
        if 'D' not in by:continue
        control=by['D']
        for arm,d in by.items():
            if arm=='D':continue
            assert d['bank']==control['bank'] and d['parent']==control['parent']
            n=len(d['proof'])
            assert n==d['item']['steps']==len(control['proof'])
            parts=['ce','use','first','pre','post']
            dif=T([[a[k]!=b[k] for k in parts] for a,b in zip(control['proof'],d['proof'])])
            extra['equality'][str(parent)+'/'+arm]=dict(steps=n,components=parts,bad=dif.sum(0).tolist(),
                all_equal=bool((dif==0).all()),metrics=d['metrics']==control['metrics'],endpoint=d['endpoint']==control['endpoint'])
    if 'combo-twin-r1/00-native.result.json' in draws:
        twins=[draws[n+'/00-native.result.json'] for n in ('combo-twin-r1','combo-tap-r1')]
        extra['twin']={k:twins[0][k]==twins[1][k] for k in ('bank','parent_sha','endpoint','metrics','component_test','witness')}
    if charges:extra['training_and_verification_s']=t.stack(charges).sum(0).tolist()
    return dict(rows=rows,pairs=pairs,groups=groups,extras=extra,isolated=samples)

