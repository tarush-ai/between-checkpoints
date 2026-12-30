def estimate():
    f=frame()
    full=[]
    rows=[]
    visits=[]
    reports=[]
    for k in f['windows'].tolist():
        if 'parentcredit'+str(k) not in inputs:continue
        p=loadpart('credit'+str(k))
        idx=ar(320).view(16,20)[:,:8]
        assert t.equal(p['physical'][idx],B[:,None]*1536+f['random'][:,:8])
        c=p['cells'][idx]
        e=p['loss'][idx].double()
        effect=join2(e[...,0],p['last'][idx],e[...,3].abs()-e[...,4].abs(),e[...,5].abs()-e[...,6].abs())
        error=(c==1)|(c==2)
        good=c<4
        full.append(t.cat([error,good],-1).double())
        v=effect.abs()*good
        weighted=div((v*error).sum((0,1,2)),v.sum((0,1,2)))
        missed=effect.abs()*error
        extreme=missed.flatten(0,2).max(0)
        reports.append(dict(W=k,weighted=weighted,largest=extreme.values,
            address=p['physical'][idx].flatten()[extreme.indices//8],site=extreme.indices%8,
            early=status_report(c[:,:,:4].reshape(-1,4)),later=status_report(c[:,:,4:].reshape(-1,4)),
            orderAgree=((e[...,7]*e[...,8]>0)&(e[...,9]*e[...,10]>0)&error[...,0]).sum()))
        rows.append(c)
        visits.append(k)
    if not visits:
        publish('inference',dict(W=f['windows']),dict(missing=True))
        return
    host=f['who'].view(16,24,8)[:,:8]
    v=t.stack(full)
    results=inference(v,host,visits,allowed.sum(1))
    err=v[...,:4]
    ok=v[...,4:]
    cross=(err.sum(0)>0)&((ok-err).sum(0)>0)
    publish('inference',dict(cells=t.stack(rows),W=T(visits,I)),dict(parents=reports,
        metrics=['carry','order','rank','fixedRank'],statistics=results,
        rates=div(err.sum((0,1,2,3)),ok.sum((0,1,2,3))),within=cross.sum((0,1,2)),
        ever=err.bool().any((0,3)).sum((0,1))))

