"""Independent read and score. Does not import the primary estimator."""
import hashlib,os,json,torch as torch
def device(x):return torch.tensor(x,dtype=torch.float64,device='cuda:0')
def run(item,grant):
    records={};tables={};n=0
    for tag in item['sources']:
        fd,digest=grant[tag]
        b=os.pread(fd,os.fstat(fd).st_size,0)
        assert item['sources'][tag]==digest==hashlib.sha256(b).hexdigest()
        records[tag]=json.loads(b)
    payload=[]
    for path,r in sorted(records.items()):
        if not path.endswith('.result.json'):continue
        receipt=records[path[:-12]+'.json']
        assert receipt['exit']==receipt['expected']==0 and receipt['item']==r['item']
        for j,q in enumerate(r['group'] if 'group' in r else [r]):
            c=q['item']
            R=device(q['rows'])
            assert len(R)==c['steps']
            assert all(v[0]==c['parent']+i+1 for i,v in enumerate(q['rows']))
            assert not device(q['component_test']['mismatches']).any()
            assert len(q['proof'])==(c['steps'] if c.get('proof') else int(c['warm']>0))
            assert q['endpoint']!=q['parent']
            if q['records']:
                assert len(q['records'])==c['steps'] and len(set(q['records']))==c['steps'] and q['axis_canary']
            if c.get('slots'):
                assert len(q['packets']['rows'])==c['steps']
                slots=[0]*c['slots']
                for i,p in enumerate(q['packets']['rows']):
                    slots[p['slot']]+=1
                    assert p['size']==51394784 and p['k']==c['parent']+i+1 and p['generation']==slots[p['slot']]
                assert slots==q['packets']['generations'] and q['packets']['backlog']==0
            m=R[c['warm']:]
            useful=16*(6*384*(4*384+3*1536)+12*1024*384+2*(13*384+4)+13*1536+16*384+12*(1024*9+1))+(6*384+5)*50304+2+14*384+4
            wall=device(q['wall_s'])
            tables[(path,str(j))]=[float(196608*len(m)/wall),float(m[:,1].sum()*useful/835500000000000/wall),float(m[:,2].sum())]
            payload.append((path.split('/')[0].rsplit('-r',1)[0],q))
            n+=c['steps']
    def cases(st,age=None,line=None):
        return [q for job,q in payload if st==job and age in (None,q['item']['parent']) and line in (None,q['item']['arm'])]
    def experiments(name):
        return [q for _,q in payload if q['item']['observer']=='test-'+name]
    def single(name):
        v,=experiments(name)
        return v
    results={}
    def grade(num,b):results['%02d'%num]='YES' if bool(b) else 'NO'
    def pair(rows,identical=True):
        for q in rows[1:]:
            assert q['endpoint']==rows[0]['endpoint'] and q['proof']==rows[0]['proof']
            assert q['bank']['seals']==rows[0]['bank']['seals']
        records=[q['records'] for q in rows if q['records']]
        if records and identical:assert len(set(map(tuple,records)))==1
        return {q['item']['observer']:q for q in rows}
    pair(cases('tap'));pair(cases('canary'))
    dev=[pair(cases('resident',p)) for p in [4320,13920,20400]]
    def train(d,k):return device([row[2] for row in d[k]['rows'][2:]]).sum()
    grade(1,all(train(d,'event')<train(d,'bare')*1.01 for d in dev))
    def whole(bank,k):return device([r[k]['wall_s'] for r in bank]).sum()
    fixed=['0-0','1-0','2-0','4-0','1-1','2-1','4-1']
    grade(6,any(whole(dev,k)<=.95*whole(dev,'0-0') for k in fixed[1:]))
    q=single('numerics');live=q['trials']
    grade(2,any(not any(any(f['tiled'][i]['changed']) for f in [q['sentinel']]+[o['activation'] for o in live]) and
        device([o['activation']['tiled'][i]['ms'] for o in live]).sum()<device([o['activation']['eager'] for o in live]).sum() for i in range(3)))
    e=[r['contraction'] for r in live]
    grade(3,all(a['legacy_changes']==0 and a['n']>0 for a in e))
    e.append(q['stress'])
    extra=single('guardproof')['controls']
    assert [a['top'][0] for a in extra]==[1,0] and not any(a['top'][1] for a in extra)
    grade(4,all(any(a[k][0] for a in e+extra) and not any(a[k][1] for a in e+extra) for k in ('threshold','top','median','sign')) and not any(a['fallback_wrong'] for a in e))
    opt=single('optimizer')['optimizer']
    grade(5,all(not any(v['changed'].values()) for v in opt) and device([v['group_ms'] for v in opt]).mean()<device([v['ref_ms'] for v in opt]).mean())
    f=[o['fused'] for o in live]
    grade(7,all(not any(o['tap']) and not o['adjoint'] and not o['output'] for o in f) and device([o['fused_ms'] for o in f]).mean()<=.95*device([o['concurrent_ms'] for o in f]).mean())
    results['08']='OPEN'
    panel=single('panel')
    g=device(panel['panel_rows'])
    assert g.shape==(240,4)
    grade(9,(g[:,3].mean()+panel['graph_setup']/240)<g[:,1:3].mean(0).min())
    d=[pair(cases('delay',p)) for p in [4320,13920,20400]]
    for x in d:assert x['test-delay']['panel_digests']==x['test-serial']['panel_digests']
    grade(10,whole(d,'test-delay')<whole(d,'test-serial') and panel['stale_rejected']==4)
    ring=experiments('ring')
    assert len(ring)==2
    grade(11,all(r['certified'] and not r['errors'] and not r['after'] and r['certified']+r['exceptions']==r['n'] for row in ring for r in row['ring']))
    held=[pair(cases('held',k)) for k in (6720,15840,26160)]
    grade(12,all(whole(held,'mixed')*1.03<=whole(held,k) for k in fixed))
    copy=cases('copy')
    pair(copy)
    sync,=[r for r in copy if r['item']['blocking']]
    async2,=[r for r in copy if r['item']['slots']==2 and not r['item']['blocking'] and not r['item']['stress']]
    grade(13,device(async2['wall_s'])<sync['wall_s'])
    fault,=[q['packets'] for q in copy if q['item']['stress']]
    first,=cases('save');direct,=cases('restartpair',13920);restored,=cases('restartpair',13940)
    grade(14,all(fault['faults'][k] for k in ('busy','duplicate','reservation','lost','incomplete')) and fault['stalls'] and
        first['full']['snapshot']==restored['parent_sha'] and direct['endpoint']==restored['endpoint'] and
        first['records']==direct['records'][:20] and restored['records']==direct['records'][20:])
    extra=cases('background')
    pair(extra)
    assert len(extra)==3 and all(win_equal(q,extra[0]) for q in extra)
    assert [len(q['background']) for q in extra]==[0,4,8]
    assert len(single('repaired')['optimizer'])==3
    assert set(single('precision')['precision'])=={'8','12','16','32'}
    test=single('precision')
    stress=test['gate_stress']
    def verdict(x):return 'YES' if bool(x) else 'NO'
    orig={'D132':verdict(device(stress['changes']).sum()==0 and device(stress['plain']).mean()>device(stress['fused']).mean())}
    assert all(device(test['precision'][str(k)]['changed'])[:,0].max()>0 for k in [8,12,16])
    orig['D135']='NO'
    assert all(q['packets']['depth']<=2 for q in extra)
    orig['D143']=verdict(device([q['wall_s'] for q in extra[1:]]).amin()<=1.01*extra[0]['wall_s'])
    integrated=[]
    for k in (4320,13920,20400):
        a=sorted(cases('integration',k),key=lambda row:(row['item']['repair'],row['item']['graph23']))
        assert len(a)==3
        ratios=device([a[0]['wall_s']]*3)/device([r['wall_s'] for r in a])
        integrated.append(dict(parity=[all(r[f]==a[0][f] for f in ('bank','endpoint','records','proof')) for r in a],gain=(ratios-1).tolist()))
    paired=[]
    for a in ['D','combined']:
        ratios=[]
        for p in [6720,15840,26160]:
            vals=pair(cases('service',p,a))
            winner,=[v for k,v in vals.items() if k not in ('p2','bare')]
            assert win_equal(winner,vals['p2'])
            rates=device([1,1,1])/device([vals['bare']['wall_s'],vals['p2']['wall_s'],winner['wall_s']])
            ratios.append([float(rates[2]/rates[0]),float(rates[2]/rates[1])])
        paired.append(ratios)
    grade(15,(device(paired)[:,:,1]>1).all())
    ratios={}
    totals={}
    for arm in ('D','combined'):
        grouped=[]
        for p in [6720,15840,26160]:
            ordered=sorted(cases('service',p,arm),key=lambda q:['bare','p2','1-0'].index(q['item']['observer']))
            grouped.append([r['wall_s'] for r in ordered])
            pair(cases('service',p))
        vals=device(grouped)
        logs=vals.log()
        d=torch.stack([logs[:,0]-logs[:,1],logs[:,0]-logs[:,2],logs[:,1]-logs[:,2]])
        avg=d.sum(1)/3
        skew=((d-avg[:,None]).square().sum(1)/6).sqrt()*2.91998558
        ratios[arm]=torch.stack([avg,avg-skew,avg+skew]).exp().tolist()
        totals[arm]=((18*196608)/vals.sum(0)).tolist()
    return dict(total_rate=totals,ratios=ratios,original=orig,integrated=integrated,graded=results,matched=paired,updates=n,blocks=[[p,i,*v] for (p,i),v in tables.items()])
def win_equal(a,b):
    return [r['digest'] for r in a['packets']['rows']]==[r['digest'] for r in b['packets']['rows']]
