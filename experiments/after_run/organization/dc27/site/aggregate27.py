"""All ledger arithmetic and uncertainty on the admitted device."""
from project27 import *
def ratio(x,y):return t.where(y>0,x.double()/y.double().clamp_min(1),-1.)
def acc(y):
    return t.stack([t.as_tensor(v,dtype=I,device=D) for v in y])
def rates(s):
    n=s[...,0];act=s[...,3]
    return [n,act]
def allocation(rows,age):
    outs={};cells={};code={};union={};decision={}
    for name in ('raw','radial'):
        r=[row['scores'][name] for row in rows]
        counts=acc([x['n'] for x in r])
        perms=acc([x['order']['count'] for x in r])
        assert ((counts[:,:,:,0].sum(2)==98304)).all()
        methods=list(r[0]['reversals'])
        rev=acc([[x['reversals'][k] for k in methods] for x in r])
        conf=acc([[x['confusion'][k] for k in methods] for x in r])
        assert (conf.sum(-1)==counts[:,None,:,:,0]).all()
        assert (rev[...,1]+rev[...,3]==rev[...,0]).all()
        for third in (-1,0,1,2):
            indices=age>=0 if third==-1 else age==third
            cnt=counts[indices].sum(0)
            perm=perms[indices].sum(0)
            vs=rev[indices].sum(0)
            cm=conf[indices].sum(0)
            for i,bank in enumerate('NDK'):
                for g,draw in [(-1,'all'),(0,'first64'),(1,'last32')]:
                    def group(a):return a.sum(-2) if g<0 else a[...,g,:]
                    key=f'{name}/{third}/{bank}/{draw}'
                    c=group(cnt[i])
                    n,total=rates(c)
                    y=group(vs[:,i]);mat=group(cm[:,i])
                    assert t.equal(mat[methods.index('end')][[2,6]].sum(),total)
                    assert t.equal(mat[methods.index('mean')][[2,6]].sum().ge(c[5]),T(True,t.bool))
                    call,tp,both,fp=y[:,:4].T
                    m=t.stack([ratio(tp,call),ratio(tp,total),ratio(both,c[6]),ratio(fp,n-total),
                        ratio(y[:,5],c[4]),ratio(y[:,8],total-c[4])],1)
                    outs[key]=dict(n=c,order=group(perm[i]),rev=y,confusion=mat,rates=m)
                    if g==-1 and third==-1:
                        chosen=T([methods.index('fixed'+str(j)) for j in [1,2,4]],I)
                        mean=m[methods.index('mean')]
                        decision[key]=dict(mean=mean[:2],sparse=m[chosen],eligible=(total>=50),
                            h05=(mean[0]>.90)&(mean[1]>.70)&(total>=50),
                            short=(m[chosen,2]>=.95)&(m[chosen,0]>=.90)&(total>=50))
        for tag in ('byte46','S6'):
            for cutoff in ('old','new'):
                a=[v['code'][tag][cutoff] for v in r]
                x=acc([v['n'] for v in a])
                for i,bank in enumerate('NDK'):
                    vals=x[:,i].sum((0,1))
                    enroll=counts[:,i,:,0].sum()
                    rates0=t.stack([ratio(vals[1],enroll),ratio(vals[0],enroll),ratio(vals[4],vals[3]),ratio(vals[6],vals[3])])
                    code[f'{name}/{tag}/{cutoff}/{bank}']=dict(n=vals,eligible=enroll,metric=rates0)
                before=acc([v['replay'] for v in a])
                after=acc([v['after'] for v in a])
                union[f'{name}/{tag}/{cutoff}']=dict(before=before[:,:,:3].sum(0),after=after[:,:,:3].sum(0),
                       all_before=before.amax(1)[:,:3].sum(0),all_after=after.amax(1)[:,:3].sum(0))
        cells[name]=dict(total=counts.sum((0,1,2)),perms=perms.sum((0,1,2)),
          thirds=t.stack([counts[age==j].sum((0,2)) for j in range(3)]),
          worst=T([x['discrepancy'] for x in r]).amax(0),max_bound=T([x['ratio'] for x in r]).max(),
          overall=rev.sum((0,2,3)),conv=acc([row['conventions'] for row in rows]).sum((0,1,2)),
          historical=counts[:,:2].sum((0,1,2)),hist_reversal=rev[:,:,:2].sum((0,2,3)),
          historical_perms=perms[:,:2].sum((0,1,2)))
        # Independent all-panel gate. No panel substitution across fixed timestamp counts.
        chosen=T([methods.index('fixed'+str(j)) for j in [1,2,4]],I)
        v=rev.sum((0,2,3));c=counts.sum((0,1,2))
        cells[name]['sparse_rates']=t.stack([ratio(v[chosen,1],v[chosen,0]),
            ratio(v[chosen,2],c[6]),ratio(v[chosen,2],v[chosen,0])],1)
        cells[name]['sparse_pass']=t.stack([decision[f'{name}/-1/{p}/all']['short'] for p in 'NDK']).all(0)
        cells[name]['dense_rates']=t.stack([ratio(v[:,1],v[:,0]),ratio(v[:,1],c[3]),ratio(v[:,2],c[6])],1)
        cells[name]['certified']={}
        for tag in ('byte46','S6'):
            z=acc([v0['code'][tag]['old']['n'] for v0 in r]).sum((0,1,2))
            cells[name]['certified'][tag]=dict(n=z,rates=t.stack([ratio(z[0],c[0]),ratio(z[1],c[0]),ratio(z[4],z[3]),ratio(z[6],z[3])]))
    return dict(methods=methods,data=outs,cells=cells,code=code,union=union,decisions=decision)
def bootstrap(y,mode):
    # Parent and paired-family cluster resampling, plus a same-third shock sensitivity.
    # Multiplicity over every active comparator. Undefined resamples are reported.
    estimates=[]
    def score(x):
        if mode=='action':return ratio(x[:,1,None]-x[:,2:4],x[:,0,None])
        missed=x[:,:1]-x[:,1:]
        return ratio(missed[:,1:]-missed[:,:1],missed[:,1:])
    obs=y.sum((0,2)).unsqueeze(0)
    for grouped in (False,True):
        n=3 if grouped else 12
        z=y.reshape(n,-1,y.size(1),32).sum(1)
        a=t.randint(n,(20000,n),generator=gen(277012+n),device=D)
        b=t.randint(32,(20000,32),generator=gen(277132+n),device=D)
        left=(a[:,:,None]==ar(n)).double().sum(1)
        right=(b[:,:,None]==ar(32)).double().sum(1)
        trial=t.einsum('bn,nij,bj->bi',left,z.double(),right)
        val=score(trial)
        valid=trial[:,0]>0
        if mode!='action':valid&=(trial[:,0,None]>trial[:,2:]).all(1)
        q=.025/(2*val.size(1))
        estimates.append(dict(usable=valid.sum(),ci=t.quantile(val[valid],T([q,1-q]),dim=0) if valid.any() else []))
    return dict(n=obs[0],effects=score(obs)[0],bootstrap=estimates)
def behavior(rows):
    tests=[r['corners'] for r in rows]
    table={}
    for tag in tests[0]['cells']:
        arr=[r['cells'][tag] for r in tests]
        data=acc([[x['n'] for x in r['strata']] for r in arr]).sum(0)
        table[tag]=dict(n=data,correct=acc([[x['correct'] for x in r['strata']] for r in arr]).sum(0),
           absolute=T([[x['abs'] for x in r['strata']] for r in arr]).sum(0),
           signed=T([[x['signed'] for x in r['strata']] for r in arr]).sum(0),
           eligible=T([a['clean'] for a in arr],I).sum(),parity=T([a['parity'] for a in arr]).max(),
           arithmetic=T([a['identity'] for a in arr]).max(),dose=T([a['delivered'] for a in arr]).max())
    y=acc([r['clusters'] for r in tests])
    compare=bootstrap(y,'action')
    assert t.equal(compare['n'][:4],table['0_20_0_0']['n'][0,5:9])
    f=[g for r in rows for g in r['factor']['rows']]
    eligible=T([q['clean'] for q in f],t.bool)
    onset=T([q['onset'] for q in f],t.bool).any(-1)
    can=eligible&onset
    hold=acc([q['removed'] for q in f]).bool()
    rec=acc([q['recovered'] for q in f]).bool()
    b=T([r['reader']['bounds'] for r in rows])
    errors=T([r['reader']['fp32_gap'] for r in rows])
    ok=(b[:,:,0]>b[:,:,1])&(errors[:,None]<.0005)
    return dict(trial=compare,table=table,full=T([r['full'] for r in tests]).max(),
         enrolled=acc([r['selection']['eligible'] for r in rows]).sum(0),
         draws=acc([r['selection']['draws'] for r in rows]).sum(0),parents=(y[:,0].sum(-1)>0).sum(),
         factors=dict(enrolled=len(f),onset=onset.sum(),eligible=eligible.sum(),qualified=can.sum(),
           removed=hold[can].sum(0),restored=rec[can].sum(0),both=(hold&rec)[can].sum(0),
           error=T([[x['recompute'] for x in r['controls']] for r in f]).amax()),
         reader=dict(reject=ok.sum(0),error=errors.max(),bounds=b))
def schedules(rows):
    result={};ranking={}
    for task in ('0','1'):
        names=['lag','uniform','midpoint','random','age','schedule','prior','mixed','persistence']
        a=[r['schedule'][task] for r in rows]
        ok=T([r['ok'] for r in a],t.bool)
        data=acc([[r['n'][k] for k in names] for r in a])
        pair=acc([[r['truth']]+[r['by_family'][k] for k in names] for r in a])
        assert t.equal(pair[:,1:].sum(-1),data[:,:,1])
        assert t.equal(pair[:,0].sum(-1),data[:,0,0])
        # Explicit second scan for adjacent true changes and endpoint-only eligibility.
        signs=acc([r['paths'] for r in a])
        flips=(signs[:,1:]*signs[:,:-1]<0)
        truth=flips.sum((1,2))
        assert t.equal(truth,data[:,0,0])
        def recover(i,j):
            return ((signs[:,i]*signs[:,j]<0)&flips[:,i:j].any(1)).sum(1)
        gain=t.stack([recover(0,j)+recover(j,20)-recover(0,20) for j in range(1,20)],1)
        assert t.equal(gain,acc([x['extra'] for x in a])-acc([x['endpoints'] for x in a])[:,1:2])
        dates=T([r['k'] for r in rows],I)[:,None]+ar(19)+1
        order=gain.flatten().argsort(descending=True,stable=True)
        ranking[task]=t.stack([dates.flatten(),gain.flatten(),ok[:,None].expand_as(gain).flatten()],1)[order]
        result[task]=dict(names=names,all=data.sum(0),qualified=data[ok].sum(0),accepted=ok,
            supported=ok.sum(),live=(ok&(truth>0)).sum(),finite=bootstrap(pair*ok[:,None,None],'calendar'),
            endpoints=acc([x['endpoints'] for x in a])[ok].sum(0),unconditional=bootstrap(pair,'calendar'),
            selective=acc([x['selective'] for x in a]).sum(0),selected_clean=acc([x['selective'] for x in a])[ok].sum(0),
            seconds=T([x['seconds'] for x in a]).sum(0),sham=T([x['sham'] for x in a]).max())
    return result,ranking
def economics(rows,orig,proof,front):
    res={}
    t0=T([r['elapsed'] for r in orig]); steps=T([len(r['train']) for r in orig],I)
    training=t.stack([T(r['train']).sum() for r in orig])
    validation=t.stack([T(r['validation']).sum() for r in orig])
    reduction=T([r['reduce'] for r in rows])
    elapsed=T([r['seconds'] for r in orig])
    prof=T([r['analysis'] for r in rows])
    code_time=T([[r['scores'][n]['elapsed'] for n in ('raw','radial')] for r in rows])
    proof0=T([r['time'] for r in proof]).sum(0)
    for tag in ('byte46','S6'):
        def request(field,cut,which):
            return acc([[r['scores'][n]['code'][tag][cut][field] for n in ('raw','radial')] for r in rows])[:,:,:which,:3].amax((1,2)).bool()
        q={}
        for cutoff in ('old','new'):
            for name in ('replay','after'):
                z=request(name,cutoff,3)
                q[cutoff+name]=dict(windows=z.sum(0),steps=(steps[:,None]*z).sum(0),time=(t0[:,None]*z).sum(0))
        alloc=acc([[x['bytes'][n+tag] for n in ('raw','radial')] for x in proof]).sum((0,1))
        q.update(bytes=alloc,onlylabels=alloc[1]*5,rawbytes=alloc[0]//2,dense=19*1536*384*4*len(rows),
                 saved_factor=(19*1536*384*4*len(rows))/(alloc[0]+alloc[2]).double(),
                 increment=ratio(alloc[2],alloc[0]))
        res[tag]=q
    select={}
    for nm in ('raw','radial'):
        for field,i in [('selective',14),('strict',16)]:
            n=acc([r['scores'][nm]['n'] for r in rows]).sum((0,1,2))
            z=acc([r['scores'][nm][field] for r in rows])[:,:,:3].amax(1).bool()
            select[nm+field]=dict(n=n[0],accepted=n[i],errors=n[i+1],coverage=ratio(n[i],n[0]),
                 agreement=1-ratio(n[i+1],n[i]),windows=z.sum(0),time=(t0[:,None]*z).sum(0))
    return dict(codes=res,select=select,train=training.sum(),verify=validation.sum(),steps=steps.sum(),
        reference=t0.sum(),readback=proof0,science=prof.sum(),sensors=code_time.sum((0,1)),
        wall=elapsed.sum(),reduce=reduction.sum(),blind=front['seconds'],
        exceptions=acc([r['raw_disagree'] for r in proof]).sum(),
        tables=acc([[list(m['tables'].values()) for m in r['methods'].values()] for r in proof]).sum(),
        front=T([[v['read'],v['forecast']] for v in front['rows'].values()]).sum(0))
def run(item):
    front=receipt('front')
    orig=[receipt('w'+str(k)) for k in item['windows']]
    rows=[r['science'] for r in orig]
    assert [r['k'] for r in rows]==item['windows']
    age=T(item['windows'],I)//9684
    assert (age.bincount()==4).all()
    proof=receipt('second')['rows']
    extra_check=None
    if 1680 in item['windows']:
        from readback27 import audit
        assert 9120 not in item['windows']
        alternative=receipt('alt')
        front['rows'].pop('9120')
        front['rows']['1680']=alternative['rows']['1680']
        front['seconds']+=alternative['seconds']
        at0=item['windows'].index(1680)
        assert proof[at0]['k']==9120
        extra_check=audit(1680,rows[at0],frame())
        proof[at0]=extra_check
    assert [r['k'] for r in proof]==item['windows']
    for r in rows:assert r['blind']==front['rows'][str(r['k'])]['seal']
    score=allocation(rows,age)
    use=behavior(rows)
    cal,rankings=schedules(rows)
    more=receipt('more')['tests']
    extra=dict(reader=acc([[[s['n'] for s in pair] for pair in x['reader']] for x in more.values()]).sum((0,1)),
              one=acc([x['geometry']['one'] for x in more.values()]).sum(0),
              two=acc([x['geometry']['two']['opposites'] for x in more.values()]).sum(0),
              four=acc([x['geometry']['four']['opposites'] for x in more.values()]).sum(0))
    return dict(score=score,behavior=use,schedules=cal,ranking=rankings,extra=extra,extra_check=extra_check,
                economics=economics(rows,orig,proof,front))
