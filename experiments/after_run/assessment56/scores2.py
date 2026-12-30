import scores1 as S
from history import *
tag=S.tag
report=S.stats_out
def switch(name):
    S.use(name)
    return S.h,S.v
h,v=switch('communities')
tag('006.url',v('url','hits')[:,0]>=10)
report['url_max']=v('url','hits').amax(0)
tag('027.clean',(v('sound','baseline')[:,:,1]>0).all(1))
tag('027.sound',(v('sound','excess')[:,1,:2,1]>0).all(1))
tag('033.div',v('div','by_divisor')[:,1]>0)
h,v=switch('poles')
report['spikes']=v('spikes').amax(0)
for i in range(3):tag('022.spike'+str(i),v('spikes')[:,i,0]>64)
for i in range(4):
    a=v('poles',i,'bounds')
    success=(a[:,:,0]>.5)&(a[:,:,0]>a[:,:,1:].amax(2))
    tag('003.'+str(i),success.all(1)&v('poles',i,'both').bool())
ids=v('poles',2,'idx')
report['top']=dict(distinct=ids.unique().numel(),address=[ids[-1]//1536,ids[-1]%1536])
a=v('lexical')
tag('051.assoc',(a[:,0,:,0]>0).all(1))
tag('051.excess',(a[:,0,:,0]>a[:,0,:,1]).all(1)&(a[:,0,:,0]>0).all(1))
# Regression of per-host change in late share on change in margin with HC3 uncertainty.
y=v('depth','net');d=v('depth','margin')
X=t.stack([t.ones_like(d),d[-1:]-d],2)
P=t.linalg.pinv(X)
b=P@(y[-1:]-y)
u=(y[-1:]-y)-X@b
lev=(X*P.mT).sum(2)
rad=4.2*((u/(1-lev[:,:,None])*P[:,0,:,None]).square().sum(1)).sqrt()
valid=(h.k<=29052-3750)
tag('058.higher',valid&((b[:,0]-rad)>0).all(1))
tag('058.lower',valid&((b[:,0]+rad)<0).all(1))
report['depth']={str(k):dict(change=b[i,0],radius=rad[i]) for i,k in enumerate(h.k.tolist()) if k in [0,2180,2640,5000,14400]}
h,v=switch('features')
for j in range(2):
    a=v('panels',j,'acc')
    f=(a[:,:,0]>=.75)&(a[:,:,1]>.5)&(v('panels',j,'above')[:,:,1]>0)&v('panels',j,'align').bool()
    t0=t.where(f[:-1]&f[1:],A(len(f)-1)[:,None],len(f)).amin(0)
    u=t0[(t0>0)&(t0<len(f))]
    def largest(arr):return (arr.sort(1).values[:,:,None]==arr[:,None,:]).sum(-1).amax(1)
    peak=largest(u[None])[0] if len(u) else I(0)
    r=t.randint(len(f),(10000,len(u)),device=gpu,generator=t.Generator(device=gpu).manual_seed(482))
    z=t0.view(12,3)
    strength=a[:,:,0].amax(0).view(12,3)
    pool=(z>0)&(z<len(f))
    matches=pool[:,:2]&pool[:,2:]&((strength[:,:2]-strength[:,2:]).abs()<=.05)
    ix=A(12)[matches.any(1)]
    lag=z[ix,2]-z[ix,matches[ix].long().argmax(1)]
    report['features'+str(j)]=dict(init=f[0].sum(),end=f[-1].sum(),incident=len(u),peak=peak,dates=h.k[u],lag=lag,
        p=((largest((r+u)%len(f))>=peak).sum()+1)/10001 if len(u) else None)
    tag('041.all'+str(j),f.all(1))
h,v=switch('vector')
for j in range(4):
    adv=v('results',j,'adv')[:,1]>0
    tag('024.demo'+str(j),adv)
    tag('024.gain'+str(j),adv&(v('results',j,'gain')[:,:,1]>0).all(1))
h,v=switch('domains')
for i in range(2):
    tag('010.pairs'+str(i),v('tasks',i,'n')>=20)
h,v=switch('language')
for j in range(2):
    a=v('past',j,'errors')
    tag('063.over'+str(j),(v('past',j,'regular')[:,1]>0)&(a>=4)&(a-a[-1]>=3))
    tag('062.exact'+str(j),(v('translation',j,'translation')>=.10).all(1)&(v('translation',j,'foil')[:,:,1]>0).all(1))
    report['errors'+str(j)]=a.max()
for j in range(3):
    a=v('facts')[:,j,:,0];d=h.k
    tag('064.type'+str(j),a[:,2]>=.2)
    # All eligible contiguous spans of >=4 visits including more than 4 on irregular grid.
    ii,jj=((d[None]-d[:,None]>=3750)&(A(len(d))[None]-A(len(d))[:,None]>=3)).nonzero(as_tuple=True)
    keep=(A(len(d))>=ii[:,None])&(A(len(d))<=jj[:,None])
    filt=(a[:,2].masked_fill(~keep,t.inf).amin(1)>=.2)&((a[:,0].masked_fill(~keep,-t.inf).amax(1)-a[:,0].masked_fill(~keep,t.inf).amin(1))<=.05+1e-8)
    mu=keep.double()@a/keep.sum(1,True) # keep.double()@a/keep.sum(1,True)
    delta=a[None]-mu[:,None]
    advance=(A(len(d))>jj[:,None])&filt[:,None]&(delta[:,:,0]>=.10-1e-8)
    sustained=advance[:,:-1]&advance[:,1:]
    allg=sustained&(delta[:,:-1,1]>=.05-1e-8)&(delta[:,:-1,5]>=.05-1e-8)
    report['plateau'+str(j)]=[filt.sum(),sustained.any(1).sum(),allg.any(1).sum()]
h,v=switch('concept')
a=v('depth')
for j,n in enumerate(['decode','fixed','damage','excess']):
    tag('059.'+n,(a[:,:,j,1]>(.5 if j<2 else 0)).any(1))
    report[n+'layer']=a[:,:,j,0].argmax(1)[t.isin(h.k,I([0,5000,14400,29052]))]
for r in ('main','reserve'):
    for i in ('3','7','11'):
        z=v(r,i,'over')
        ok=(v(r,i,'acc')[:,:,0]>=.85).all(1)
        tag('065.reader'+r+i,ok)
        y=z[:,0,0]
        peak=(y>y.roll(1))&(y>y.roll(-1))&(h.k>5000)&(h.k<29052)
        valid=(z>0).all((1,2))&(v(r,i,'damage')[:,:2,1]>.1).all(1)&(v(r,i,'excess')[:,:,1]>0).all(1)
        both=peak&valid
        ix=both.nonzero().flatten()
        q=0
        for l in ix.tolist():
            for m in ix[ix>=l+2].tolist():
                trough=l+1+y[l+1:m].argmin()
                if ((z[[l,m],:,0]-z[trough,:,0])>=.5).all():q+=1
        report[r+i]=[ok[h.k>=5000].all(),peak.sum(),both.sum(),q]
S.finalize('scores2')
