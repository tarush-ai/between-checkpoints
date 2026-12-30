from lab31 import *
keys=[7920,8160,8400,17040,17280,17520]
def limits(x):
    a=x.std(0)/len(x)**.5
    b=x.view(2,3,*x.shape[1:]).mean(1).std(0)/2**.5
    y=x.mean(0);z=6*t.maximum(a,b)
    return t.stack([y,y-z,y+z,a,b],-1)
def curves(v):
    out=[]
    for name in ['alternate','ulp','randomulp','native','fixed','random','opposite','delay']:
        z=T(v['curves'][name])
        d=z-T(v['curves']['sham'])
        y=d[:,:,0]
        row=dict(k=v['parent'],arm=name,dose=v['movement'][name],loss=y,gap=d[:,:,1],tv=z[:,:,2],
                 accuracy=z[:,:,3:],initial=y[0],last=y[-1],area=.5*((y[1:]+y[:-1])*T(v['visits']).diff()[:,None]).sum(0),
                 peak=y.abs().amax(0),absmean=y.abs().mean(0))
        out.append(row)
    return out
def numerics(d,r):
    out=[]
    for arm in ['ulp','randomulp','alternate','fixed','native','opposite','random','delay']:
        shift=d['paired'][arm]
        assert shift.shape==(6,2,32)
        mean=shift.mean(2);radius=6*shift.std(2)/32**.5
        ok=(mean.abs()+radius<.0005)
        branch=T(r['curves'][arm])
        clean=T(r['curves']['sham'])
        skill=(t.minimum(branch[:,:,3:],clean[:,:,3:]).amin(2)>=.75)
        three=(ok&skill)[1:].unfold(0,3,1).all(-1)
        resolved=mean[0]-radius[0]>.001
        renewed=three.any(0)&resolved
        order=(((mean[0]>.001)&(mean[-3:].abs()<.0005).all(0)))
        row=dict(k=r['parent'],arm=arm,lower=mean-radius,upper=mean+radius,initial=resolved,
            skill=skill,sustained=three,recovered=renewed,point=order)
        if arm in d['contrib']:
            base=d['contrib']['sham']
            test=d['contrib'][arm]
            active=(test>.001)&(base.abs()<.0005)
            missing=(base>.001)&(test.abs()<.0005)
            reciprocal=(active[1:]&active[:-1]).any(-1)&(missing[1:]&missing[:-1]).any(-1)
            lead=base.argmax(-1)!=test.argmax(-1)
            row.update(leader=lead,gained=active.sum(-1),lost=missing.sum(-1),reciprocal=reciprocal,
                repeated=(lead[1:]&lead[:-1]).any(0),joint=(renewed&reciprocal[1:].any(0)),
                max_effect_difference=(test-base).abs().amax((1,2)))
        out.append(row)
    return out
def run(item):
    rows=[receipt('p'+str(k)) for k in keys]
    inputs=[prior('p'+str(k)) for k in keys]
    assert all(r['passed'] and not r['pilot'] and r['parent']==k for k,r in zip(keys,rows))
    bank=[u for r in rows for u in curves(r)]
    num=[u for r,d in zip(rows,inputs) for u in numerics(d,r)]
    def collect(name):return t.stack([u[name] for u in num if u['arm']=='ulp'])
    numerical={k:collect(k).sum() for k in ['leader','gained','lost','reciprocal','repeated','initial','recovered','joint','point']}
    numerical.update(maximum=collect('max_effect_difference').amax(),eligible=collect('skill').all(1).sum(),
        leader_tests=collect('leader').numel(),transitions=collect('reciprocal').numel())
    conf=T([a['forecast']['correct'] for a in rows])
    f=conf.mean(-1)
    adj=f[:,-1:]-f[:,:-1]-.05
    hits=T([a['forecast']['best'] for a in rows],I)==T([a['forecast']['winner'] for a in rows],I)[:,None]
    forecast=dict(scores=conf,mean=f.mean(0),range=limits(adj),per_task=conf.mean(0),
          per_task_range=limits(conf[:,-1:]-conf[:,:-1]-.05),best_hits=hits.sum((0,2)),eligible=conf.numel()//4,
          correct=(conf*32).sum((0,2)),n=len(keys)*64,above=T([a['forecast']['above'] for a in rows]).sum(),
          max=T([a['forecast']['largest'] for a in rows]).amax(),mae=T([a['forecast']['mae'] for a in rows]).mean((0,2)),
          leave_one=(adj.sum(0)-adj>0).all(-1),gain=f[:,-1].mean()-f[:,:-1].mean(0).max(),finite=(adj.mean(0)>0).all())
    values=t.stack([d['pred'] for d in inputs])
    truth=values[:,2]
    predicted=t.stack([truth*0,values[:,3],values[:,1],values[:,0]],1)
    for_floor=[]
    for threshold in [0,1.e-7,1.e-6,1.e-5,.001]:
        above=truth.abs()>threshold
        counts=(above[:,None]*(.5+.5*predicted.sign()*truth[:,None].sign())).sum((0,2,3))
        for_floor.append(dict(threshold=threshold,n=above.sum(),correct=counts,by_task=above.sum((0,2))))
    forecast.update(floors=for_floor,typical=quant(truth.abs().flatten()),qualified=(T([r['clock'] for r in rows])[:,:2,:,3:].amin((1,3))>=.75))
    # Use single-date utility averaged over both task panels. Draw uniform date independently per triple.
    information=T([r['info'] for r in rows]).view(2,3,2)
    rank=information.mean(2).argmax(1)
    random=t.randint(3,(2,),device=D,generator=gen(314333))
    mid=t.ones_like(rank)
    def by(arm,key):return t.stack([u[key] for u in bank if u['arm']==arm]).view(2,3,-1)
    impact=by('fixed','last')
    take=t.stack([impact[ar(2),x] for x in (rank,mid,random)],1)
    paired=take[:,:1]-take[:,1:]
    diff=paired.mean(2)-.001
    candidates=t.stack([by(a,'last') for a in ['native','fixed','random','opposite','delay']],2)
    edge=candidates[:,0]-candidates[:,2]
    means=edge.mean(2)
    timing=dict(info=information,design=t.stack([rank,mid,random]),scores=take,paired=paired,
       required=diff,mean=diff.mean(0),passes=(diff.mean(0)>0).all(),
       margin=diff.mean(0)-6*diff.std(0)/2**.5,upper=diff.mean(0)+6*diff.std(0)/2**.5,
       arms='native fixed random opposite delay',outcomes=candidates,edge=edge,pooled=means,
       native_and_matched=(means[:,:2]>.001).all(1),task_joint=(edge[:,:2,:]>.001).all((1,2)),
       doses=T([[r['movement'][k] for k in ['native','fixed','random','opposite','delay','ulp','randomulp']] for r in rows]))
    timing['skill_arms']='sham native fixed random opposite delay'
    timing['qualified']=T([[r['curves'][a] for a in timing['skill_arms'].split()] for r in rows])[:,:,[0,-1],:,3:].amin((2,4))>=.75
    timing['all_qualified']=timing['qualified'].all((0,1))
    timing['mean_impact']=candidates.mean((0,1,3))
    timing['uniform']=impact.mean(1)
    timing['against_uniform']=take[:,0]-impact.mean(1)
    timing['terminal']=impact[:,-1]
    timing['retrospective_oracle']=impact.mean(2).amax(1)
    timing['edge_both']=((edge[:,:2,:]>.001).all((1,2))).sum()
    timing['edge_pooled_both']=((means[:,:2]>.001).all(1)).sum()
    timing['each_comparison']=(diff>0).sum(0)
    timing['both_comparisons']=(diff>0).all(1).sum()
    forecast['each_comparison']=(adj>0).sum(0)
    forecast['all_comparisons']=(adj>0).all(1).sum()
    forecast['upper_abs']=T([a['forecast']['largest'] for a in rows])
    control=[u for u in num if u['arm']=='randomulp']
    numerical['control']={k:t.stack([u[k] for u in control]).sum() for k in ['leader','initial','recovered','joint','reciprocal']}
    numerical['support_by_arm']={a:{k:t.stack([u[k] for u in num if u['arm']==a]).sum() for k in ['initial','recovered','point']} for a in rows[0]['curves'] if a not in ['sham','wipe','repeat']}
    checks= T([r['parity']['alignment'] for r in rows]).sum(0)
    logs=[u for u in bank if u['arm']=='alternate']
    ranges={k:quant(T([r['parity'][k] for r in rows])) for k in ('max_error','dose','dot','n','prediction_cos')}
    stats=[]
    for arm in ['alternate','native','fixed','delay','opposite','random','ulp','randomulp']:
        group=[u for u in bank if u['arm']==arm]
        x=t.stack([u['loss'] for u in group])
        tv=t.stack([u['tv'] for u in group])
        stats.append(dict(arm=arm,initial=x[:,0].mean(),last=x[:,-1].mean(),visits=x.mean((0,2)),
             magnitude=x.abs().mean((0,2)),largest=x.abs().amax(),tv=tv.mean((0,2)),terminal_tv=tv[:,-1].mean(),
             above=(x[:,-1]>.001).sum(),below=(x[:,-1]<-.001).sum(),last_max=x[:,-1].abs().amax(),
             area=t.stack([u['area'] for u in group]).mean(),full_dose=t.stack([T(u['dose']) for u in group]).mean()))
    forecast['min_gain_by_task']=(conf[:,-1:]-conf[:,:-1]).mean(0).amin(0)
    forecast['eligible_tasks']=forecast['qualified'].sum()
    forecast['all_practically_small']=(truth.abs().max()<=.001)
    timing['selected_dates']=T(keys,I).view(2,3)[ar(2),rank]
    timing['per_policy']=take.mean((0,2))
    timing['dose_range']=t.stack([timing['doses'].amin(0),timing['doses'].amax(0)])
    return dict(arms=bank,numeric=num,forecast=forecast,timing=timing,fork=numerical,alignment=checks,
       ranges=ranges,stats=stats,
       changed=T([r['parity']['n'] for r in rows]),dose=T([r['parity']['dose'] for r in rows]),
       errors=T([r['parity']['max_error'] for r in rows]),strict=T([r['parity']['strict'] for r in rows],I).sum(),
       gains=T([r['parity']['dot'] for r in rows]),future=t.stack([r['loss'] for r in logs]),eligible=len(rows))
