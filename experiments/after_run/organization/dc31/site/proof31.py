"""Independent reductions of retained summaries with a second arithmetic path."""
from lab31 import *
def bound(z):
    x=z.sum(-1)/2
    m=x.sum(-1)/32
    se=(((x-m[...,None])**2).sum(-1)/(32*31)).sqrt()
    return t.stack([m,m-6*se,m+6*se],-1)
def test(tag,x,y,tol=1.e-11):
    if not t.is_tensor(y):y=T(y)
    assert x.shape==y.shape,(tag,x.shape,y.shape)
    err=(x.double()-y.double()).abs().max()
    assert err<tol,(tag,err)
    return err
def moment():
    scores=[];audit=[];values=[];task=[];losses=[];counts=[];tot=[]
    for k in [7920,8160,8400,17040,17280,17520]:
        n='p'+str(k);d=prior(n);r=receipt(n)
        assert r['restored'] and r['passed'] and r['parent']==k
        trail={a['arm']:a for a in r['arms']}
        assert trail['anchor']['last']==trail['sham']['last']==r['endpoint']
        assert len({a['last'] for a in r['arms'] if a['arm'] in ('alternate','sham','randomulp','ulp')})==4
        p,j,y,w=d['pred']
        test('truth',y,d['contrib']['alternate'][1]-d['contrib']['sham'][1])
        test('entry',w,d['contrib']['sham'][0])
        forecasts=t.stack([p*0,w,j,p])
        hit=t.where((y==0)|(forecasts==0),.5,((forecasts>0)==(y>0)).double())
        correct=hit.sum(-1)/32;scores.append(correct);values.append(y)
        test('signs',correct,r['forecast']['correct'])
        curve=T(r['clock'])[:,:,0];v=T(r['visits'])
        gap=(19*curve-(20-v[:,None])*curve[0]-(v[:,None]-1)*curve[-1]).abs().sum(0)/(19*6)
        audit.append(test('clock',gap,r['info']));task.append(gap.mean())
        losses.append(t.stack([d['paired'][a][-1].mean(-1) for a in ('native','fixed')]))
        x=d['contrib']['ulp'];b=d['contrib']['sham']
        reciprocal=[]
        for i in range(2,6):
            def difference(l,r):
                return ((l[i-1:i+1].amin(0)>.001)&(r[i-1:i+1].abs().amax(0)<.0005)).any(-1)
            reciprocal.append(difference(b,x)&difference(x,b))
        counts.append(t.stack(reciprocal))
        tot.append((b.argmax(-1)!=x.argmax(-1)).sum())
    hit=t.stack(scores)
    x=hit.mean(2)
    delta=x[:,3,None]-x[:,:3]
    group=delta.reshape(2,3,3).mean(1)
    sd=((delta-delta.mean(0)).square().sum(0)/30).sqrt()
    corr=(group[0]-group[1]).abs()/2
    dates=t.stack(task).reshape(2,3).argmax(1)
    y=t.stack(losses).reshape(2,3,2,2)
    return dict(hits=(hit*32).sum((0,2)),gains=delta.mean(0),
        lower=delta.mean(0)-6*t.maximum(sd,corr),upper=delta.mean(0)+6*t.maximum(sd,corr),
        practical=(t.stack(values).abs()>.001).sum(),curvature_error=t.stack(audit).amax(),
        top=dates,edge=y[:,0]-y[:,2],reciprocal_after_first=t.stack(counts).sum(),lead=t.stack(tot).sum())
def implant():
    d=prior('imprint');r=receipt('imprint')
    assert t.equal(d['clean'],d['sham']) and t.equal(d['clean'],d['reset'])
    out=[]
    for i,(a,b,c) in enumerate([('plant','reverse','shuffle'),('weak','weak_reverse','weak_shuffle')]):
        x,y,z=[d[n].double() for n in (a,b,c)]
        delta=t.stack([(x-y)*.5,x-z,x-d['clean'],d['clean']-y])
        q=r['checks'][i]['rows'][-1]
        vec=t.cat([delta[:,:,0],delta[:2,:,1]])
        avg=vec.sum(1)/512
        rad=3.5*((vec-avg[:,None]).square().sum(1)/(511*512)).sqrt()
        err=test('means',avg,q['check']['effects'],2.e-5)
        test('bands',rad,q['check']['bound'],2.e-5)
        absolute=delta[:2,:,1].abs().sum(1)/512
        accuracy=T(r['choice'][a][-1][0])
        test('correct',x[:,2].mean(),accuracy.mean())
        selective=(absolute<.02).all()
        reliable=accuracy.min()>=.75
        signed=(avg[:4]-rad[:4]>.02).all()&((avg[4:].abs()+rad[4:])<.02).all()
        assert bool(signed)==bool(q['check']['signal'])
        passed=bool(q['check']['pass_gate']) and bool(selective) and bool(reliable)
        out.append(dict(arm=a,error=err,signed=signed,absolute=absolute,selective=selective,
            reliable=reliable,choice=accuracy,passed=passed,targets=avg[:4],correct_controls=T([r['choice'][n][-1][0] for n in (b,c)])))
    return out
