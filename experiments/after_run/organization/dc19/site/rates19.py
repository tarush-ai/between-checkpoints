"""Useful rate and capacity on one GPU. Match original clocks."""
from metrics18 import T,ledger,summary,inference
import torch as t
def stats(z):
    w=z['item']['warm']
    rows=T(z['rows'][w:])
    assert rows.shape[0]==z['item']['steps']-w
    wall=T(z['elapsed'])
    train=rows[:,3].sum()
    save=rows[:,6].sum()
    target=rows[:,1]
    n=T(len(rows)*96*2048)
    useful=ledger(target)[1].sum()
    def rates(w):
        return dict(s=float(w),packed=float(n/w),valid=float(target.sum()/w),mfu=float(useful/w/835.5e12),gpuhB=float(w*1e9/n/3600))
    measured=z.get('packets',{}).get('rows',[])[w:]
    storage=T([r['size'] for r in measured]).sum() if measured else T(0)
    snapshots=T([s['bytes'] for s in z['saves'] if s['step']>z['item']['parent']+w]).sum()
    q=z['packets']
    return dict(parent=z['item']['parent'],arm=z['arm'],n=len(rows),timers={name:summary(x) for name,x in zip(z['format'][2:],rows[:,2:].T)},
        bytes=float(storage),save_bytes=float(snapshots),content_MB_s=float(storage/1e6/wall),combined_MB_s=float((storage+snapshots)/1e6/wall),
        all=rates(wall),trainer=rates(train),common_submit=rates(train+save),setup=z['setup'],drain=z['drain'],
        memory=z['peak'],cache=z['reserved'],host=z['checkpoints']['capacity']+q.get('capacity',0),
        depth=q.get('depth'),debt=q.get('outstanding'),stall=q.get('wait'),
        age=summary(T([r['age'] for r in measured])) if measured else None,
        checkpoint=summary(T([r['age'] for r in z['checkpoints']['rows']])))
def final(docs):
    groups={};roles={}
    for ref,z in docs.items():
        if not ref.endswith('native.result.json') or 'checkpoints' not in z:continue
        x=stats(z)
        p=x['parent']
        x['id']=ref
        r=docs[ref.replace('.result','')]
        x['lifetime']=r['end']-r['start']
        x['process_mfu']=float(T(x['all']['mfu'])*x['all']['s']/x['lifetime'])
        roles[ref]=x
        groups.setdefault(p,{})[x['arm']]=x
    pairs=[]
    for parent,g in groups.items():
        if 'p0' not in g:continue
        a,b=[docs[g[n]['id']] for n in ('p0','p2')]
        assert a['endpoint']==b['endpoint'] and a['origin']==b['origin'] and a['environment']==b['environment']
        assert [x['snapshot'] for x in a['saves']]==[x['snapshot'] for x in b['saves']]
        assert t.equal(T(a['rows'])[:,:2],T(b['rows'])[:,:2])
        assert a['item']['warm']==b['item']['warm']==(20 if g['p0']['n']==240 else 4)
        assert g['p0']['n']==g['p2']['n'] in (16,240)
        rates=T([g[n]['all']['mfu'] for n in ('p0','p2')])
        pairs.append(dict(parent=parent,n=g['p0']['n'],ratio=float(rates[1]/rates[0]),rates=rates.tolist()))
    short=T([p['rates'] for p in pairs if p['n']==16])
    assert len(short)==6
    z=plan_pairs(short)
    if z:
        z["upper"]=float(T(z["geometric"]).square()/z["lower"])
    # Unique retention for the actual long-pair design, exclusive of metadata and scratch.
    long=[x for x in roles.values() if x['n']==240]
    assert len(long)==2
    seconds=T([q['lifetime'] for q in long]).sum()
    raw=T(260*51394784+2*(12*305579520+916738976))
    n=T([6,12,*z['balanced_pairs']])
    return dict(roles=roles,pairs=pairs,short=z,n=n.tolist(),long_seconds=float(seconds),long_payload=float(raw),
        six_twelve_gb=(n*raw/1e9).tolist(),six_twelve_cost=((seconds*1.25*n/3600+1.5)*4.162962962962962).tolist())
def summary19(docs):
    assessed={}
    for ref,x in docs.items():
        if 'checkpoints' in x and 'item' in x:assessed[ref]=stats(x)
    # 60M throughput baseline measured in the new short P0-like controls.
    base,=[x for x in docs.values() if 'arms' in x]
    c=T(base['arms']['bare']['mean_ms'])/1000
    w=T([16*1536,16*2112,12*3072])
    rows=T([96,160,192])
    steps=T([29052,29901,38157])
    fp32=4*w
    fixed=240*fp32
    examples=fp32*rows
    primary=fixed+2*examples
    lower=primary*steps
    basecap=T([0,39191838720+489897984+1118842490304+8083316736+16166633472+24249950208,
        60015771648+625164288+2183078292480+11252957184+22505914368+33758871552])
    layers=T([16,16,12])
    width=T([384,528,768])
    windows=steps//20
    audits=windows//10*20
    rest=(8*w+rows*2047*5+16*w+2*layers*(width*3+4)*4+64*(width+5)*4+layers*256+8*w+rows*64+512)*steps+8*w*windows*19+2048*layers*audits
    hybrid=rest+basecap+64*fp32*steps+(176*fp32+2*examples)*audits
    rich=rest+basecap+lower
    larger=rich[1:]
    floorcap=basecap+lower
    sink=rich/steps/c
    capacity=dict(hybrid=hybrid.tolist(),rich=rich.tolist(),lower_with_base=floorcap.tolist(),
        MB_s_at_bare=(sink/1e6).tolist(),outage_5min_GB=(300*sink/1e9).tolist(),
        GB60_reclaim_s=(60e9/sink).tolist(),host_two_packet_MB=(2*primary/1e6).tolist(),
        full_hidden_bf16_GB=(rows*2048*w*2/1e9).tolist())
    # Preserve timing interactions. Baseline intervals are host submit then GPU event deltas.
    marks={}
    for ref,z in docs.items():
        if z.get('arm') not in ('p5','resident','export','bare') or not ref.endswith('result.json'):continue
        if ref.startswith('base-r1/') and z['arm'] in ('p5','export'):continue
        for row in z['rows'][4:]:
            for name,v in row['marks'].items():
                marks.setdefault(z['arm'],{}).setdefault(name,[]).append(v)
    for g in marks.values():
        for k,x in g.items():g[k]=T(x).mean(0).tolist()
    # Tie combined storage to actual physical v3d field spans in writer order.
    sizes={}
    for row in docs.values():
        if 'layouts' not in row:continue
        parts=row['fields']
        for k,r in parts.items():
            value=T(r['bytes'])
            sizes[k]=dict(offset=r['offset'],shape=r['shape'],dtype=r['dtype'],clock=r['phase'],
                bytes=r['bytes'],MiB=float(value/2**20),GB_29052=float(value*29052/1e9),GiB_29052=float(value*29052/2**30))
        assert T([x['bytes'] for x in sizes.values()]).sum()==51394784
    life=T([29767904,29052*51394784,305638389,1331*305579520,122*916738976])
    life=dict(components=life.tolist(),GB=float(life.sum()/1e9),GiB=float(life.sum()/2**30))
    return dict(capacity=capacity,marks=marks,field_map=sizes,lifetime=life,assessed=assessed,larger_incl_base=larger.tolist(),larger_provision=(1.2*larger+600e9).tolist(),
           larger_gib=(larger/2**30).tolist(),tariff=(larger/1e9*.00390625).tolist(),conditional=dict(fixed=fixed.tolist(),per_row_field=examples.tolist(),
            floor=primary.tolist(),total=lower.tolist(),unconfirmed_60s=(primary*60/c).tolist(),
            MB_s_at_60M_clock=(primary/c/1e6).tolist(),cap_with_reserve=(lower*1.2+600e9).tolist()))

def plan_pairs(r):
    # Noncentral-t integration at boundary pairs using deterministic bisection.
    from metrics18 import student,solve,tail
    v=(r[:,1]/r[:,0]).log()
    df=T([5])
    s=v.std()
    sd=t.stack((s,s*(df/solve(.00001,12,lambda x:tail(x,df),T([.05]))).sqrt()[0]))
    assert sd.min()>0
    delta=-T(.99).log()/sd
    def power(n,grid):
        q,f=student(n,grid)
        return f(n.sqrt()*delta)
    lo=sd*0+2
    hi=t.maximum(((3.1/delta)**2+12).ceil(),lo+10)
    assert (power(hi,8192)>=.9).all()
    for _ in range(22):
        mid=((lo+hi)*.5).floor()
        ok=power(mid,8192)>=.9
        lo=t.where(ok,lo,mid+1)
        hi=t.where(ok,mid,hi)
        if t.equal(lo,hi):break
    assert t.equal(lo,hi)
    prev=power((hi-1).clamp_min(2),32768)
    actual=power(hi,32768)
    assert ((prev<.9)|(hi==2)).all() and (actual>=.9).all()
    q,_=student(T([6]),32768)
    assert 2.01504<float(q)<2.01506
    return dict(log_ratios=v.tolist(),sd_log=float(s),upper_sd=float(sd[1]),geometric=float(v.mean().exp()),
       lower=float((v.mean()-q*s/T(6).sqrt()).exp()),raw_pairs=hi.tolist(),balanced_pairs=((hi/6).ceil()*6).tolist(),
       powers=actual.tolist(),prior=prev.tolist())
