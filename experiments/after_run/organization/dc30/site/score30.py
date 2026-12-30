from lab30 import *
keys=[720,2160,5760,10800,15840,20160,23040,27840]
dev=[0,1,3,5];held=[2,4,6,7]
def limits(v):
    assert len(v)==4
    m=v.mean(0);a=v.std(0)/2;b=v.view(2,2,*v.shape[1:]).mean(1).std(0)/2**.5
    radius=6*t.maximum(a,b)
    return t.stack([m,m-radius,m+radius,a,b],-1)
def regression(X,y,Z):
    mean=X.mean(0);scale=X.std(0).clamp_min(1e-10)
    C=(X-mean)/scale
    a=t.linalg.solve(C.T@C+len(X)*.01*t.eye(X.size(1),device=D,dtype=F),C.T@(y-y.mean()))
    return (Z-mean)/scale@a+y.mean()
def describe(v):
    # Candidate last. Positive means the required improvement against this control.
    adj=.95*v[:,:-1]-v[:,-1:]
    mean=v.mean(0)
    best=mean[:-1].argmin()
    return dict(scores=v,mae=mean,limits=limits(adj),best=best,gain=1-mean[-1]/mean[best].clamp_min(1e-15),
      passes=(adj.mean(0)>0).all(),wins=(adj>0).all(1).sum(),loo=(adj.sum(0)-adj>0).all(1))
def forecast(a,b,s):
    x=a[:,:,s];y=b[:,:,s,0]-x[:,:,:,0]
    base=[0,1,2,3,4,5,6,17]
    sets=[[0,1],[0,1,2,3,5],base]+[base+[j,j+4] for j in (8,9,10,7)]
    groups=[];control=[]
    for parity in (0,1):
        r=x[dev,parity::2].flatten(0,2)
        v=y[dev,parity::2].flatten()
        sample=x[held,1-parity::2]
        test=y[held,1-parity::2]
        fits=[t.zeros_like(test),t.zeros_like(test)+v.mean()]
        for z in sets:fits.append(regression(r[:,z],v,sample[...,z]))
        groups.append((t.stack(fits,-1)-test[...,None]).abs())
        control.append(t.stack([test.mean((1,2)),(test.abs()>.001).sum((1,2))],1))
    all0=t.stack(groups,1)
    return dict(**describe(all0.mean((1,2,3))),parity=all0.mean((2,3)),by_depth=all0.mean((0,3)),dates=t.stack(control),
         per_parent=test[0].numel()*2,n=test.numel()*2,signal=y[held].abs().mean(),meaningful=(y[held].abs()>.001).sum())
def hit(a,b):
    return .5+.5*a.sign()*b.sign()
def compare(v):
    # parent x visit x layer x (norm,identity,block,partial,full) x address
    order=v[...,::2]-v[...,1::2]
    early=order[:,0];late=order[:,1]
    same=t.stack([hit(early[:,:,1],early[:,:,q]).mean((1,2)) for q in (2,3,4)],1)
    answers=late[:,:,4]
    acc=t.stack([hit(early[:,:,q],answers).mean((1,2)) for q in [0,4,1]],1)
    challenge=acc[:,-1:]-acc[:,:2]-.05
    destructive=v[:,0,:,2]<0
    partial=v[:,0,:,3]<0
    full=v[:,0,:,4]<0
    return dict(acc=acc,mean=acc.mean(0),advantage=limits(challenge),passes=(challenge.mean(0)>0).all(),
      same=same,within=same.mean(0),ties=(answers==0).sum(),n=answers.numel(),
      destructive=destructive.sum(),address_count=full.numel(),partial=partial.sum(),deleted=full.sum(),
      flip=(destructive!=full).sum(),rotation=((v[:,0,:,1]*v[:,0,:,4])<0).sum(),
      gain=acc[:,-1].mean()-acc[:,:2].mean(0).max(),correct=t.stack([(early[:,:,q]*answers>0).sum() for q in [0,4,1]]))
def error(inputs,field):
    train=[u[field].reshape(-1,9).double() for i,u in enumerate(inputs) if i in dev and field in u]
    tests=[inputs[i][field].reshape(-1,9).double() for i in held]
    if not train or not min([len(a) for a in train+tests]):return dict(support=False)
    # Equal weights by parent, a common deterministic prefix after randomized orientation.
    n=min(map(len,train))
    merged=t.cat([x[:n] for x in train])
    def augment(x):
        return t.cat([x,x[:,3:6].roll(1,0),x[:,3:6].roll(2,0)],1)
    train=augment(merged)
    sets=[[0],[0,1,2],[0,1,2,9,10,11],[0,1,2,12,13,14],[0,1,2,3],[0,1,2,4],[0,1,2,5],[0,1,2,6,7],[0,1,2,3,4,5]]
    vals=[];scale=[]
    for data in tests:
        test=augment(data)
        y=test[:,8]
        pred=[y*0]+[regression(train[:,idx],train[:,8],test[:,idx]) for idx in sets]
        vals.append((t.stack(pred,1)-y[:,None]).abs().mean(0))
        scale.append(t.stack([y.abs().mean(),test[:,0].abs().mean(),test[:,4].abs().mean()]))
    errors=t.stack(vals)
    # Compare error-distribution sets individually as well as to the non-error controls.
    return dict(support=True,**describe(errors),sample=[len(x) for x in tests],train=len(train),levels=t.stack(scale),
      all_vs_base=limits(.95*errors[:,:5]-errors[:,-1:]),vs_ce=1-errors[:,-1].mean()/errors[:,1].mean().clamp_min(1e-15),
      relative_to_base=1-errors.mean(0)/errors.mean(0)[:5].amin().clamp_min(1e-15))
def run(item):
    vals=[prior('p'+str(k)) for k in keys]
    for i in [0,1]:
        assert 'individual' not in vals[i]
        vals[i]['individual']=prior('r'+str(keys[i]))['individual']
    reports=[receipt('p'+str(k)) for k in keys]
    assert all(r['parent']==k for k,r in zip(keys,reports))
    inputs=[t.stack([r[k] for r in vals]).double() for k in ['start','later','pair']]
    A,B,V=inputs
    forecast0=[forecast(A,B,s) for s in (slice(32),slice(32,40),slice(40,44))]
    return dict(held=T(keys,I)[held],exposures=[len(v['motion']) for v in vals],forecast=forecast0,
      names='persistence mean prior forward gain shifted repeated random true',compare=compare(V[held]),
      motion=error(vals,'motion'),individual=error(vals,'individual'),error_models='zero CE base shift1 shift2 peak concentration entropy gradient distribution',
      compare_models='isolated last identity',same='block partial full')
