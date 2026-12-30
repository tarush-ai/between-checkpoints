"""Design-based and clustered summaries retain all nulls, failures and high-leverage sites."""
def outcomes(d):
    e=d['effects'].double()
    v=d['local'].double()
    loss=e[:,:,:,0,0]-e[:,:,0:1,0,0]
    F0=t.maximum(T(.001),5*v[:,:,3])
    silent=(v[:,:,1]<.01)&(loss[:,:,2].abs()<F0)&(loss[:,:,7].abs()<F0)
    before=loss[:,:,19]-loss[:,:,18]
    after=loss[:,:,23]-loss[:,:,22]
    r=v[:,:,2]>0
    interaction=loss[:,:,[13,15,17]]-loss[:,:,[12,14,16]]-loss[:,:,2,None]
    own=loss[:,:,2]
    sign=(before*after<0)&(before.abs()>F0)&(after.abs()>F0)
    focal=loss[:,:,9]-loss[:,:,8]
    other=loss[:,:,11]-loss[:,:,10]
    return join2(own>F0,own< -F0,silent,silent&(loss[:,:,3]>F0)&(loss[:,:,4]>F0),
        r,r&sign,(interaction[:,:,0].abs()>interaction[:,:,2].abs()+F0),
        (focal*other<0)&(focal.abs()>F0)&(other.abs()>F0)).double()

def events(a):
    # Actual before/during loss contrast on identical addresses and held sites.
    # Estimator requires agreement across the two halves. Stress includes fresh selection each trial.
    d=a.diff(dim=0)
    fields=[]
    for delta in (0.,.001,.002,-.002):
        v=d+delta
        half=v.reshape(*v.shape[:-1],2,2,2).mean((-3,-1))
        first=half[...,0].abs()>.001
        valid=first&(half[...,0]*half[...,1]>0)&(half[...,1].abs()>.001)
        quiet=d.abs().mean(-1)<.0005
        rank0=half[...,0].abs().argsort(-1,descending=True)[...,:2]
        selected=valid.gather(-1,rank0)
        fields.append(dict(shift=delta,n=valid.numel(),first=first.sum(),both=valid.sum(),reselected=selected.sum(),
            selectedN=selected.numel(),quiet=quiet.sum(),quietPass=(valid&quiet).sum()))
    return fields

def estimate():
    f=frame()
    rows0=[]
    changes=[]
    anchors=[]
    panel=[]
    combined=[]
    control=[]
    for k in f['primary'].tolist():
        groups=[loadpart('causal'+str(k)+'x'+mode) for mode in ('pilot','backbone')
            if 'parentcausal'+str(k)+'x'+mode in inputs]
        d={key:t.cat([a[key] for a in groups]) for key in ['physical','who','r','q','miss','quiet','effects','local','overlap']}
        ix=(d['physical']//1536).argsort(stable=True)
        d={k0:v[ix] for k0,v in d.items()}
        n=len(ix)//16
        assert t.equal(d['physical'].view(16,n),f['random'][:,:n]+1536*B[:,None])
        u=outcomes(d)
        panel.append(u.view(16,n,8,-1))
        host=d['who'].view(16,n,8)
        anchors.append(host)
        vals=d['effects'][:,:,2,0,0]-d['effects'][:,:,0,0,0]
        changes.append(vals.view(16,n,8))
        extreme=vals.abs().flatten().topk(8).indices
        rows0.append(dict(W=k,miss=d['miss'].sum(),nonhit=u[d['miss']].mean((0,1)),hit=u[~d['miss']].mean((0,1)),
              early=u[:,:4].mean((0,1)),later=u[:,4:].mean((0,1)),quiet=u[d['quiet']].mean((0,1)),
              crowded=u[top(d['overlap'])].mean((0,1)),loss=quant(vals.flatten()),
              cases=join2(d['physical'][extreme//8],d['who'].flatten()[extreme],d['q'].flatten()[extreme],vals.flatten()[extreme])))
        if 'parentcausal'+str(k)+'xenrich' in inputs:
            add=loadpart('causal'+str(k)+'xenrich')
            est=outcomes(add).mean(1)/add['pi'][:,None]
            layer=[]
            var=[]
            for b in range(16):
                v=add['physical']//1536==b
                layer.append(est[v].sum(0)+u.view(16,n,8,-1)[b].mean(1).sum(0))
                nh,N=add['nh'+str(b)],add['Nh'+str(b)]
                cells=outcomes(add)[v].mean(1)
                vv=[]
                for j in range(8):
                    sub=cells[add['cell'][v]==j]
                    if len(sub)>1:vv.append(sub.var(0)*N[j].double().square()*(1-nh[j]/N[j])/nh[j])
                    else:vv.append(t.ones_like(est[0])*N[j].double().square()/4)
                var.append(t.stack(vv).sum(0))
            combined.append(dict(W=k,estimate=t.stack(layer).sum(0)/23521,conditionalSE=t.stack(var).sum(0).sqrt()/23521))
        if 'parentcausal'+str(k)+'xfollow' in inputs:
            pairs=loadpart('causal'+str(k)+'xfollow')
            if 'effects' in pairs:
                joint=outcomes(pairs).mean(1).view(-1,2,8)
                control.append(dict(W=k,n=len(joint),contrast=(joint[:,0]-joint[:,1]).mean(0),
                    gap=norm(pairs['match'][::2]-pairs['match'][1::2]).max()))
    assert all(t.equal(host,v) for v in anchors)
    v=t.stack(panel)
    v0=t.stack(changes)
    results=inference(v,host,f['primary'],allowed.sum(1))
    ever=v[:,:,:,:,3].bool().any((0,3))
    limits=t.stack([hypergeometric(len(members[b]),n,ever[b].sum()) for b in range(16)])
    publish('inference',dict(indicators=v.byte(),zero=v0,who=host,interval=limits),
        dict(metrics='harmDeletion helpDeletion silent costlySilence radialSupport radialFlip excessPeer doseSwitch'.split(),
            sample=n,random=results,dates=rows0,combined=combined,matched=control,calibration=events(v0.double()),
            silenceEver=ever.sum(1),exactAddressLimits=limits,oppositeVisits=((v0>.001).any(0)&(v0<-.001).any(0)).sum()))

