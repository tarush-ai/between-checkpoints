"""Conditional finite challenge. No reuse of the original copy families."""
from ordered27 import *
from uses27 import End,clean
from corners27 import nominate,trial
from schedule27 import assay
def novel(seed,task):
    r=t.rand(64,48000,generator=gen(seed),device=D).topk(40,1).indices+32
    i,j=(9,21) if task else (12,22)
    if task:r[:,j-1]=r[:,i-1]
    p=r[:,:32].clone();p[:,0]=50279
    x=p.repeat_interleave(2,0)
    x[::2,-8:]=r[:,i-8:i];x[1::2,-8:]=r[:,j-8:j]
    y=t.stack([r[:,[i,j]],r[:,[j,i]]],1).flatten(0,1)
    return x,y
def challenge(w,u,k,v,tags,seed):
    x,y=novel(seed,0)
    cc=[End(z,x) for z in w]
    a=t.stack([t.cat([c.prod[l][:64,u[l]] for l in range(16)],1) for c in cc]).double()
    L=t.stack([clean(c,y) for c in cc])
    cal=(L[:,64:,2]>0).reshape(21,32,2).sum(1)
    length=v.norm(dim=-1)
    v2=v/length[:,:,None]
    arrays=[a,a*length[:,None]];vectors=[v,v2]
    f=[predict(x0,r[[0,-1]],k) for x0,r in zip(arrays,vectors)]
    locked=[seal(x0,r[[0,-1]],m) for x0,r,m in zip(arrays,vectors,f)]
    print('LOCK',seed,locked,flush=True);os.fsync(1)
    masks=[]
    for q,r,m,word in zip(arrays,vectors,f,tags):
        n,_=surface(q,r)
        z=t.stack([(r*r[0]).sum(-1),(r*r[-1]).sum(-1)],1)
        b=.1*n+1e-10
        claim=score(q,z,n)
        truth=lab(claim,b)
        disp=(q[2:]-q[:-2])
        lin=(q[1]-q[0])*(q[-1]*z[0,1]-q[0]*z[0,0])+(q[-1]-q[-2])*(q[-1]*z[-1,1]-q[0]*z[-1,0])-n
        alt=lin+(disp*(q[-1]*z[1:-1,1,None]-q[0]*z[1:-1,0,None])).sum(0)
        assert (alt-claim).abs().max()<1e-9
        e,rad=interval(q,word,z[[0,-1]],n)
        cert=safe(e,rad,b)
        m['guard']=lab(e,b)*cert
        assert t.equal(m['guard'][cert],truth[cert])
        masks.append(truth)
    sel=nominate(a,v,masks,f,seed)
    print('DRAW',seed,sel[-1]['seal'],flush=True);os.fsync(1)
    result=trial(cc,a,v,u,y,L,cal,*sel[:3])
    out=dict(seed=seed,clean=cal[[0,20]],draw=sel[-1]['draws'],candidates=sel[-1]['eligible'],
        clusters=result['clusters'],full=result['full'],n={k:[d['n'] for d in a['strata']] for k,a in result['cells'].items()},
        parity=t.stack([a['parity'] for a in result['cells'].values()]).max(),
        dose=t.stack([a['delivered'] for a in result['cells'].values()]).max(),time=result['time'])
    if seed%100==0:
        out['calendar']=assay(cc,L,w,u,[(x,y),novel(seed+49,1)],k)['1']
        from holdback27 import factors
        out['factors']=factors(cc,u,L,cal,y)
    return out
def sweep(ring,cfg):
    k,=cfg['windows']
    w=[ring[k+i] for i in range(21)]
    assert cfg['extended']
    u=frame()
    a=t.stack([rows(i,u) for i in range(k,k+21)]).double()
    pair=t.stack([writers(w[j],u) for j in (0,20)])
    blind=receipt('front')['rows'][str(k)]['seal']
    assert blind==seal(a,pair,predict(a,pair,k))
    v=t.stack([writers(z,u) for z in w])
    words=[encode(t.stack([(z*z[0]).sum(-1),(z*z[-1]).sum(-1)],1))[0] for z in (v,v/v.norm(dim=-1,keepdim=True))]
    rows0=[challenge(w,u,k,v,words,2790000+100*k+j) for j in range(16)]
    return dict(k=k,panels=rows0,blind=blind),dict(fixed=t.stack(words))
