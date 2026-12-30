"""Second estimator built directly from signed job receipts. No primary scorer imports."""
import os,hashlib,json,torch
def D(x):return torch.as_tensor(x,dtype=torch.float64,device='cuda')
def run(item,grant):
    raw={};members={};extra={};measured=[];steps=0;payloads=0;proofs=0
    for label,pin in item['sources'].items():
        f,key=grant[label]
        data=os.pread(f,os.fstat(f).st_size,0)
        assert hashlib.sha256(data).hexdigest()==pin==key
        raw[label]=json.loads(data)
    for label,v in sorted(raw.items()):
        if not label.endswith('.result.json'):continue
        info=raw[label[:-12]+'.json'];c=info['item']
        assert info['exit']==info['expected']==0 and info['reason'] is None
        if c['kind']=='stats':
            assert c['mode'] not in extra
            extra[c['mode']]=v
            continue
        assert c==v['item'] and len(v['rows'])==c['steps']==v['executed']
        steps+=c['steps']
        tag,line,k=c['tag'],c['arm'],c['parent']
        arm=(tag,line,k,c.get('twin',int(c['observer']=='p2')))
        assert arm not in members
        members[arm]=v
        r=D(v['rows'])
        assert r[:,0].tolist()==list(range(k+1,k+1+c['steps']))
        assert len(v['proof'])==(c['steps'] if tag=='audit' else 1)
        if line!='U':assert D(v['component_test']['mismatches']).sum()==0
        if tag=='audit':
            assert len(v['field_tests'])==c['steps']
            for q in v['field_tests']:
                assert {'E','F','N','legacy','T512','movement','arg','M','scores','CE'}<=set(q)
                assert max(q.values())==0
                proofs+=1
        if c.get('slots'):
            sent=v['packets']
            assert sent['backlog']==0 and sent['depth']<=2
            gen=[0,0]
            for j,u in enumerate(sent['rows']):
                slot=u['slot'];gen[slot]+=1
                assert u['generation']==gen[slot] and u['size']==51394784 and u['k']==k+1+c.get('publish_from',0)+j
                payloads+=u['size']
            assert gen==sent['generations']
        after=r[c['warm']:]
        useful=16*(6*384*(4*384+3*1536)+12*1024*384+2*(13*384+4)+13*1536+16*384+12*(1024*9+1))+(6*384+5)*50304+2+14*384+4
        sec=D(v['wall_s'])
        measured.append([label,float(96*2048*len(after)/sec),float(after[:,1].sum()*useful/835500000000000/sec)])
    def bypair(tag,line,k):return [members[tag,line,k,i] for i in (0,1)]
    def change(a,b):
        assert a['bank']['seals']==b['bank']['seals'] and a['parent']==b['parent']
        return D([r[4]-s[4] for r,s in zip(b['rows'],a['rows'])]).sum()/4
    base=[change(*bypair('AA','U',k)) for k in [3840,5760,10080,14640,22080,26880]]
    tol=torch.stack(base).abs().amax()
    assert tol==extra['calibrate']['tolerance'] and tol>extra['calibrate']['unit']
    noise=D([abs(a['wall_s']-b['wall_s']) for k in [3840,26880] for a,b in [bypair('AA','D',k)]]).max()*1000/3
    cases=[change(*bypair('service' if k in (5520,24960) else 'numeric','U',k)) for k in [5520,8160,10800,17280,24960,27360]]
    v=torch.stack(cases);mean=v.sum()/6
    interval=(mean+D([-1,1])*2.015048373*((v-mean).square().sum()/30).sqrt())
    eq='YES' if (interval.abs()<=tol).all() else 'NO' if interval[0]>tol or interval[1]<-tol else 'OPEN'
    sec=D([[[r['wall_s'] for r in bypair('service',line,k)] for k in (5520,24960)] for line in ('U','D','combined')])
    rates=589824/sec
    ratios=rates[:,:,1]/rates[:,:,0]
    agg=(ratios[:,0]*ratios[:,1]).sqrt()
    gains=(rates[2,:,1]/rates[1,:,0]).prod().sqrt()
    overhead=(sec[:,:,1]-sec[:,:,0]).sum(1)*1000/6
    for k in (5520,24960):
        a,b=bypair('service','D',k)
        c,d=bypair('service','combined',k)
        for field in ('endpoint','bank','parent','proof'):assert all(r[field]==a[field] for r in (b,c,d))
        assert b['records']==d['records']
    recovery=members['pressure','D',13920,1]
    again=members['cold','D',13940,1]
    assert recovery['endpoint']==again['parent'] and again['parent_sha']==recovery['verified_snapshot']['image']
    assert again['component_test']['exact_all']==20
    p=recovery['packets']
    assert all(p['faults'][n] for n in ['lost','duplicate','incomplete','busy','reservation']) and p['stalls']
    assert extra['gap']['frontier']==13938 and extra['custody']['frontier']==13940 and extra['custody']['verified']==27
    assert extra['gap']['terminal']==extra['custody']['terminal']==again['parent_sha']
    ix=extra['index'];tests=ix['tests']+extra['challenge']['tests']
    assert [r['query'] for r in tests]==list(range(1,11)) and not any(r['errors'] for r in tests)
    clock=D([[r['seconds'][t] for t in ('step','index','range','resident')] for r in tests]).sum(0)+D([0,ix['build_s'],ix['range_build_s'],ix['range_build_s']])
    yn=lambda x:'YES' if bool(x) else 'NO'
    assert proofs==12
    # Independently reprice full strict custody from the number of addresses,
    # model parameters and schedule. Genesis and native restore are distinct.
    import math
    words=76394880
    rows=24_576
    genesis=(287*rows+56+512+32*192+312*384)*4+1048576
    stride=genesis+4*(28+2*96)*rows
    def byte_count(n):
        return genesis+n*stride+4*words*(1+math.ceil(n/20))+58869+(8*words+416)*math.ceil(n/240)
    assert stride==51394784 and payloads==27*stride
    assert all(r['oracle'] for r in tests)
    cards={'01':'OPEN','02':'OPEN','03':yn((overhead[0]/overhead[1]-1).abs()>=.10) if overhead[1].abs()>noise else 'OPEN',
        '04':'YES','05':eq,'06':'OPEN','07':yn(ratios.amin()>=.9),'08':yn(clock[1]<clock[0]),
        '09':yn(all(label[:-5]+'.result.json' in raw for label in raw if not label.endswith('.result.json'))),'10':'NO'}
    return dict(cards=cards,finite={'01':yn(agg[0]>=.99),'02':yn(agg[1]>=.99),'05':yn(mean.abs()<=tol),'06':yn(gains>1)},
        timings=measured,loss=interval.tolist(),index=clock.tolist(),noise=float(noise),overhead=overhead.tolist(),retention=agg.tolist(),
        optimized=float(gains),payloads=payloads,steps=steps,
        payload_model=[byte_count(n) for n in [29042,29052]],milestones=[int((ratios>=p).sum()) for p in (.85,.90,.95,.99)],
        speedup=torch.cat([((sec[1]/sec[2]).prod(0)).sqrt(),gains.reshape(1)]).tolist(),
        sensitivity=float(agg[0]/agg[1]),fraction=float((overhead[0]-overhead[1]).abs()/overhead[1].abs()))
