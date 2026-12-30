"""Independent scoring from sealed raw observations. No trainer or primary metric imports."""
import os,json,hashlib,torch as torch
def device(data):return torch.tensor(data,dtype=torch.float64,device='cuda:0')
def run(item,grant):
    source={}
    for key,ref in item['sources'].items():
        f,pin=grant[key]
        data=os.pread(f,os.fstat(f).st_size,0)
        assert ref==pin==hashlib.sha256(data).hexdigest()
        source[key]=json.loads(data)
    cases={}; times={};checks={};traces={};probes={};live=[]
    d=384
    cost=16*(6*d*(4*d+3*1536)+12*1024*d+2*(13*d+4)+13*1536+16*d+12*(1024*9+1))+(6*d+5)*50304+2+14*d+4
    for k,result in source.items():
        if not k.endswith('.result.json'):continue
        job=source[k[:-12]+'.json']
        c=result['item']
        assert job['exit']==0 and job['item']==c
        live.append((job['start'],job['end']))
        if 'grouped' in result:
            ev=result['grouped']
            assert ev['matched'] and len(ev['times'])==8 and ev['bad']==[1] and ev['rollback']==4
            checks[k]=dict(recovered=True,compared=ev['times'])
            continue
        if 'unsupported' in result:
            assert c['arm']=='m96'
            continue
        n=c['steps'];warm=c['warm'];arm=c['arm'];p=c['parent']
        dates=device(result['bank']['rows'])
        assert (dates[:,0].diff()==1).all() and int(dates[0,0])==p+1
        assert len(dates)==n and (dates[:,1]*2048-dates[:,1]==dates[:,2]).all()
        tag=result['component_test']
        mask=device(tag['mismatches'])!=0
        assert mask.shape[1]==8 and not (mask.sum(0)!=device(tag['steps_with_difference'])).any()
        good=int(torch.count_nonzero(~mask.any(1)))
        assert good==tag['exact_all']
        checks[k]=dict(verified=good,rows=len(mask),bad=mask.sum(0).tolist())
        if c['mode']=='restart':
            link=c['job']+'/'+c['slot']+'.result.json'
            prev=source[link]
            assert result['parent_sha']==prev['full']['snapshot'] and result['parent']==prev['endpoint']
            assert good==n and prev['full']['step']==p
        if c['mode']=='trace':
            v=result['trace']
            counters=device([row[1:3] for row in v['kernels'] if not row[0].lower().startswith(('memcpy','memset','[memory]'))])
            assert int(counters[:,0].sum())==v['events']
            assert abs(float(counters[:,1].sum())-v['sum_us'])<.005
            assert 0<v['union_us']<=v['span_us']+.001
            for row in result['planes']:
                width=2048 if arm=='stride' or 'stride' in c.get('parts',[]) else 2047
                assert row['shape']==[48,2048,50304] and row['copy_shape']==[48*width,50304]
                assert row['copy_bytes']==48*width*50304*2 and row['size']==48*2048*50304*2
                assert row['distinct']==(width==2047) and row['contiguous']
                # Net live bytes can fall while an allocation is made. Test the actual storage.
                if 'removed_ranges' in v:
                    assert row['destination_nbytes']==row['copy_bytes'] and not row['destination_offset']
                    assert row['source_nbytes']==row['size'] and v['removed_ranges']>0
                    assert not any(q[0].startswith(('dc22/','DistributedDataParallel.','Optimizer.step#')) for q in v['kernels'])
                assert row['final_adjoint_max']==0
            if 'canonical' in result:
                assert result['canonical']['match'] and result['canonical']['bytes']==51394784
            traces[k]=[arm,v['events'],v['union_us'],len(result['planes']),'removed_ranges' in v]
        if 'operations' in result:
            for op,r in result['operations'].items():
                vals=device(r['ms'])
                a,b=[vals[vals[:,0]==i,1] for i in (0,1)]
                assert len(a)==len(b)==6
                probes[k+'/'+op]=dict(ratio=float(torch.prod(a/b).pow(1/6)),matches=[pair['changed']==0 for pair in r['compare']])
        if c['mode']!='time':continue
        assert n==24 and warm==4
        if arm in ('window','fenced'):dt=device(result['window_s'])
        else:
            assert len(mask)==n
            x=device(result['rows'])
            assert torch.equal(x[:,:2],dates[:,[0,2]]) and (x[:,2]>0).all()
            dt=x[4:,2].cumsum(0)[-1]
        assert dt>0 and dt<=job['end']-job['start']
        useful=(dates[4:,1].sum()*2047)*cost
        assert arm not in cases.setdefault(p,{})
        cases[p][arm]=(k,result)
        times[k]=dict(rate=float(20*96*2048/dt),mfu=float(useful/dt/8355000000000.),work=int(useful),per=float(dt/20),
            amortized=float((dt*12+result['install_s'])/240),peak=result['peak'])
    live.sort()
    assert all(a[1]<=b[0] for a,b in zip(live,live[1:]))
    pairs={};witness={};aggs={}
    for p,series in cases.items():
        if 'D' not in series:continue
        ref,doc=series['D']
        def find(a,b):
            return [n for n in a if a[n]!=b.get(n)]
        for arm,(name,o) in series.items():
            assert o['parent']==doc['parent'] and o['bank']['seals']==doc['bank']['seals'] and o['parent_sha']==doc['parent_sha']
            a=o['witness'];b=doc['witness']
            if not a:
                assert arm=='m96'
                witness[name]=dict(omitted='one microbatch peak challenge')
            else:
                assert set(a)==set(b) and len(a['pre'])==len(b['post'])==99
                witness[name]=dict(pre=len(find(a['pre'],b['pre'])),post=len(find(a['post'],b['post'])),
                    layers=[j for j in range(16) if a[str(j)]!=b[str(j)]],metrics_equal=o['metrics']==doc['metrics'])
            for ctrl in ('D','F','U','fenced','isolated','fresh',*[a for a in series if a.startswith('minus_')]):
                if ctrl==arm or ctrl not in series:continue
                u=times[series[ctrl][0]];v=times[name]
                x=device([u['per'],u['amortized'],u['peak']])
                y=device([v['per'],v['amortized'],v['peak']])
                tag=('held' if p in (3600,12720,23040) else 'dev')+'/'+arm+'/'+ctrl
                aggs.setdefault(tag,[]).append([float(x[0]/y[0]),float(x[1]/y[1]),float((x[2]-y[2])/x[2])])
    for tag,seq in aggs.items():
        m=device(seq)
        if len(seq)==3:
            ratios=m[:,0].log()
            mean=ratios.sum()/3
            half=4.30265272975*((ratios-mean).square().sum()/6).sqrt()
            interval=torch.stack([(mean-half).exp(),(mean+half).exp()]).tolist()
        else:interval=[]
        pairs[tag]=dict(geo=float(m[:,0].prod()**(1/len(seq))),adjusted=float(m[:,1].prod()**(1/len(seq))),ci=interval,
            minimum=float(m[:,0].min()),mem=float(m[:,2].sort().values[(len(seq)-1)//2]),median=float(m[:,0].sort().values[(len(seq)-1)//2]))
    share=None
    if all(all(q in cases.get(p,{}) for q in ['U','D','F']) for p in (3360,11520,21840)):
        u,d,f=device([[times[cases[p][q][0]]['per'] for p in (3360,11520,21840)] for q in ('U','D','F')]).sum(1)
        if d>u:share=float((f-u)/(d-u))
    links={};controls={};figures={};exact={};phase={}
    for key,d in source.items():
        if not key.endswith('.result.json'):continue
        c=d['item'];arm=c['arm'];p=c['parent']
        if 'proof' in d:
            if arm=='D':controls[p]=d
        if 'stress' in d and d.get('pre_update_weight'):
            a=d['stress']
            assert a['defensive_nan'] and a['bytes']==9885339648
            tests=device(a['runs'])
            assert (tests[:,1:]==1).all() and len(tests)==4 and len(tests[:,0].unique())==2
            for name,v in d['head'].items():
                assert [v[n]['size'] for n in ('ce','scaled','input','weight')]==[98256,1,37748736,19316736]
                exact[name]=[m for m,r in v.items() if r['changed']]
        if 'rotary_checks' in d['policy']:
            flags=d['policy']['rotary_checks']
            assert len(flags)==64
            checks[key]['rotary_ok']=all(a==b==0 for a,b in flags)
        if 'zero' in d:
            checks[key]['sign_probe']={k:{q:u['changed'] for q,u in m.items()} for k,m in d['zero'].items()}
            for m in d['zero'].values():
                for w in m.values():
                    assert w['zero_sign']+w['numerical']==w['changed']
        if 'highwater' in d:
            m=d['highwater']
            x=device([v[1:] for v in m['markers']])
            assert (x[:,1].diff()>=0).all() and (x[:,0]<=x[:,1]).all()
            first=int(x[:,1].argmax())
            assert int(x[first,1])==m['peak']
            if 'complete_peak' in m:assert m['requested_peak']==m['complete_peak']==m['reconstructed'] and m['requested_final']==m['last']==m['complete_last']
            value=m.get('requested_peak',m['peak'])
            checks[key]['allocator']=dict(phase=m['markers'][first][0],matches=(value==m['reconstructed'] and m['last']==m.get('requested_final',m['final']) and value==m['peak_event']['bytes']+m['before_peak']),peak=m['peak'],entry=m['original_baseline'])
        if 'trace' in d and 'removed_ranges' in d['trace']:
            rr=d['trace']
            assert len(d['planes'])==int(arm!='tap')*2
            phase[key]={k:[len(values),float(device(values)[:,0].mean()*len(values))] for k,values in d['segments'].items()}
            assert rr['events']>0 and abs(rr['uncovered_us']-rr['span_us']+rr['union_us'])<.001
            assert len(d['segments']['optimizer'])==1
            counts=[]
            for row in rr['cpu']:
                path,n,cpu,gpu,net=row
                if '50304' in path and ('slice_backward' in path or 'clone' in path) and path.split(' ')[0] in ('aten::copy_','aten::fill_') and '[48, 204' in path:
                    counts.append([n,gpu])
            checks[key]['shift_fill_copy']=device(counts).sum(0).tolist() if counts else [0,0]
        if c['mode']=='time' and arm=='metric':assert d['policy']['immediate_faults']==3
        if c['mode']=='time' and 'unsupported' not in d:
            # Re-check the science-relevant switches against this specific launch.
            cfg=d['policy']
            assert cfg['micro']==(int(arm[1:]) if arm.startswith('m') and arm[1:].isdigit() else 48)
            assert cfg['fa']==(arm!='U') and cfg['defensive']
            assert cfg['dispatch']==(c['line']=='D' and 'dispatch' not in c.get('parts',[arm]))
            assert bool(cfg['workspace'])==(c['line']=='D' or arm=='FW')
            assert cfg['private_names']==((c['line']=='D' and arm!='cache') or arm=='FC')
    for key,d in source.items():
        if not key.endswith('.result.json') or 'proof' not in d or d['item']['arm']=='D':continue
        p=d['item']['parent']
        if p not in controls:continue
        base=controls[p]
        assert d['bank']['seals']==base['bank']['seals'] and len(base['proof'])==len(d['proof'])
        links[key]=dict(changed_steps=[i+1 for i,u in enumerate(d['proof']) if u!=base['proof'][i]],unchanged=d['endpoint']==base['endpoint'])
    twin='combo-twin-r1/00-native.result.json'
    if twin in source:
        ref=source[twin]
        new=source['combo-tap-r1/00-native.result.json']
        assert ref['bank']==new['bank'] and ref['item']['parts']==new['item']['parts']
        assert ref['parent']==new['parent'] and ref['endpoint']==new['endpoint']
        assert ref['metrics']==new['metrics'] and new['canonical']['match']
        checks[twin]['matched_pair']=True
    for k,row in pairs.items():
        row['absolute_latency_change']=float((1/device(row['geo'])-1).abs())
    return dict(verified=True,proof=links,aligned=exact,phases=phase,scope='finite receipt audit',pairs=pairs,times=times,fields=checks,witness=witness,traces=traces,isolated=probes,share=share)

