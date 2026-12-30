"""Recompute recurrence, thinning, service and instrument summaries from prior measurements."""
from lab32 import *
def original(s):
    hist=[r for r in s['paired'] if r['assessment']=='endpoint']
    frozen={r['id']:r for r in s['dc25']}
    cells=[]
    for r in hist:
        k=r['id'];z=[u for u in s['decisions'] if u['id']==k and u['step'] in [29042,29052]]
        row=T([[bool(q['matched']),bool(q['same']),bool(q['A']),bool(q['D'])] for q in z],t.bool)
        both=row.all(0) if len(row)==2 else T([0,0,0,0],t.bool)
        expected=T([r['matched']=='True',r['carrier']=='True'],t.bool)
        prior=T([frozen[k]['match']=='True',frozen[k]['carrier']=='True'],t.bool)
        cells.append(dict(id=k,count=len(z),steps=[q['step'] for q in z],joint=both,historical=expected,
          later=prior,agreed=t.equal(expected,prior),simple=t.equal(both[:2],expected)))
    mat=t.stack([c['historical'] for c in cells])
    simple=t.stack([c['joint'] for c in cells])
    tiers=T([r['tier']=='local hit' for r in hist],t.bool)
    assert all(r['carrier'] in ('True','False','') for r in hist)
    tested=T([r['carrier']!='' for r in hist],t.bool)
    return dict(n=len(hist),carrier_tested=tested.sum(),counts=mat.sum(0),raw=simple.sum(0),cells=cells,all_equal=all(c['agreed'] for c in cells),
       local=mat[tiers].sum(0),narrow=mat[~tiers].sum(0),sites=[c['id'] for c in cells if bool(c['historical'][1])])
def calendar(s):
    output=[];coverage=[]
    def track(v,j):
        good=j[v]
        first=good[0] if len(good) else T(-1,I)
        loss=j[(~v)&(j>first)&(first>=0)]
        back=good[good>loss[0]] if len(loss) else j[:0]
        repeat=j[:-1][v[1:]&v[:-1]]
        suffix=j[v.flip(0).long().cumprod(0).flip(0).bool()]
        return t.stack([z[0] if len(z) else T(-1,I) for z in [good,repeat,loss,back,suffix]])
    for tag in ['scores1','scores2','release']:
        for i,r in enumerate(s[tag]):
            key=r['diagnostic']
            j=T([int(z) for z in r['observed_W'].split()],I)
            p=T([int(z) for z in r['passing_W'].split()],I)
            assert j.numel() and j.unique().numel()==len(j) and t.isin(p,j).all()
            j=j.sort().values
            yes=t.isin(j,p)
            assert t.equal(j[yes],p.sort().values)
            keep=ar(len(j))%2==0;keep[-1]=True
            full=track(yes,j);half=track(yes[keep],j[keep])
            # Independent loss-return test using the two bounding positives.
            def lost(x):
                ids=ar(len(x))[x]
                return (ids[-1]-ids[0]+1>len(ids)) if len(ids) else T(0,t.bool)
            assert bool(lost(yes))==bool(full[3]>=0)
            assert bool(lost(yes[keep]))==bool(half[3]>=0)
            changed=full!=half
            pattern=(full>=0)!=(half>=0)
            output.append([tag,key,len(j),int(keep.sum()),int(yes.sum()),full,half])
            coverage.append(t.stack([changed.any(),pattern.any(),changed[0],pattern[1],pattern[3],yes.any(),yes[-1]]))
    flags=t.stack(coverage)
    return dict(rows=output,n=len(output),earlier_only=(flags[:,5]&~flags[:,6]).sum(),counts=flags.sum(0),fields='any_date any_status first_date repeat_status return_status positive terminal')
def systems(s):
    bank=[r for r in s['blocks'] if r['tag']=='service']
    assert len(bank)==12
    data=[]
    for k in ['U','D','combined']:
        a=next(r for r in s['systems'] if r['line']==k)
        z=[]
        for p in ['5520','24960']:
            row=sorted([r for r in bank if r['line']==k and r['parent']==p],key=lambda r:r['on'])
            assert [r['on'] for r in row]==['False','True'] and row[0]['bank']==row[1]['bank']
            assert all(int(r['measured'])==3 for r in row)
            z.append([float(r['seconds']) for r in row])
        w=T(z);x=w[:,0]/w[:,1]
        point=x.prod().sqrt()
        error=(x[1].log()-x[0].log()).abs()/2
        ci=point*(T([-1,1])*6.313751515*error).exp()
        delta=(w[:,1]-w[:,0]).sum()*1000/6
        pooled=(6*196608)/w.sum(0)
        recon=t.cat([pooled,point.view(1),delta.view(1),ci])
        raw=T([*json.loads(a['pooled']),float(a['geomean']),float(a['added']),*json.loads(a['log_t90_descriptive'])])
        data.append(dict(line=k,seconds=w,retained=x,point=point,interval=ci,added=delta,rates=pooled,error=(recon-raw).abs().max()))
    return dict(lines=data,cross=(data[1]['seconds'][:,0]/data[2]['seconds'][:,1]).prod().sqrt(),
        speed=t.sqrt((data[1]['seconds']/data[2]['seconds']).prod(0)),passing_85=(t.stack([r['retained'] for r in data])>=.85).sum())
def instruments(s):
    ws=[w for i in range(9) for w in receipt('w'+str(i))['windows'] if w['start'] not in s['quiet']]
    assert len(ws)==12
    names=ws[0]['order']
    raw=[r for w in ws for r in w['rows']]
    assert len(raw)==504 and all(w['order']==names for w in ws)
    tasks=['copy','retrieval','language']
    valid=T([r['eligible'] for r in raw],t.bool)
    loss=T([r['scores'] for r in raw],I)[...,12]
    means=t.stack([loss[valid[:,a],:,a].sum(0).double()/valid[:,a].sum()/1.e7 for a in range(3)],1)
    common=T([r['common'] for r in raw])
    oracle=T([r['oracle_s'] for r in raw])
    timing=[r['timing'] for r in raw]
    shared=common[::2,:2].sum()+oracle.sum()
    day=(ar(504)%42)//2
    def clock(f):return T([f(q) for q in timing])
    clocks={k:clock(lambda q:q['time'].get(k,0)) for k in timing[0]['time']}
    empty=day.double()*0
    grad=clock(lambda q:q['gradient'][0])
    costs=[]
    for k in names:
        body=clocks.get(k,empty).clone()
        fit=empty.clone();extra=empty.clone()
        if k in ['writes','nativePair']:body+=clocks['writeLens']
        if k in ['jacobian','jacobianFit','hybrid']:extra+=grad
        if k in ['tuned','tunedFit','hybrid','frozenTuned']:
            active=(day==0) if k=='frozenTuned' else (day>=0)
            fit+=clock(lambda q:q['affine'])*active;extra+=common[:,2]*active
        if k.startswith(('J','frozenJ')) or k=='hybrid':
            step={'Jstep5':5,'Jstep20':20}.get(k,99 if k.startswith('frozen') else 1)
            active=day%step==0
            j=int(k[-1]) if k[-1] in '0123' else 0
            fit+=clock(lambda q:q['J'][j])*active;extra+=common[:,3]*active
        if k.startswith(('seed','warm','cold','SAE','frozenSAE','epoch')) or k in ['hybrid','frozenBoth']:
            step=5 if '5' in k else 20 if '20' in k else 99 if 'frozen' in k else 1
            active=day%step==0
            solver=clock(lambda q:q['fit'][0 if k.startswith('epoch') else -1])
            if k.startswith('warm'):
                solver=T([q['warm'][str(step)][1][-1] if (i%42)//2 and ((i%42)//2)%step==0 else q['fit'][-1] for i,q in enumerate(timing)])
            fit+=solver*active
            if k!='hybrid':extra+=common[:,2]*active
            tag={'hybrid':'SAE','frozenBoth':'frozenSAE'}.get(k,k)
            if not tag.endswith('Lens'):body+=clocks[tag+'Lens']
        if k=='hybrid':
            for f in ['attention','logits','writeLens','identity','tuned','J0']:body+=clocks[f]
        if k.endswith('Fit') and k[:-3] in clocks:body+=clocks[k[:-3]]
        if k=='lastEdit':body=empty;fit=empty;extra=common[:,1]+oracle
        costs.append(t.stack([body,fit,extra],1))
    measured=t.stack(costs)
    marginal=measured.sum((1,2))
    worst=measured.sum(2).amax(1)
    total=marginal+shared
    reference={(r['task'],r['method']):r for r in s['scores']}
    estimate=T([[float(reference[(a,k)]['fixed205']) for a in tasks] for k in names])
    components=T([json.loads(reference[('copy',k)]['expense']) for k in names])
    errors=t.stack([(means-estimate).abs().amax(),(components-measured.sum(1)).abs().amax(),
      (marginal-T(s['clock']['increment'])).abs().amax(),(total-T(s['clock']['total'])).abs().amax(),
      (worst-T(s['clock']['slowest'])).abs().amax()])
    include=T([k not in ['hybrid','prefix','coin','shuffled','doseNorm','lastEdit'] for k in names],t.bool)
    def frontier(time):
        x=means[:,None,:];y=time[:,None,None]
        dominates=(x<=x.transpose(0,1))&(y<=y.transpose(0,1))&((x<x.transpose(0,1))|(y<y.transpose(0,1)))
        return include[:,None]&~(dominates&include[:,None,None]).any(0)
    a=frontier(marginal);b=frontier(total)
    registered=T([[k in json.loads(v['readers']) for v in s['front']] for k in names],t.bool)
    return dict(order=names,tasks=tasks,support=valid.sum(0),regret=means,seconds=marginal,standalone=total,slowest=worst,
      components=measured.sum(1),common=shared,front=a,standalone_front=b,worst_front=frontier(worst),error=errors,
      exact=t.equal(a,registered) and t.equal(a,b),within=(errors<1e-8).all(),held=valid.numel(),admitted=include)
