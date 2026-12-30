"""Separated historical comparison. Only this grant knows the nominated IDs."""
from readers26 import *
def prompts(split):
    q=t.rand(256,48000,device=D,generator=gen(256400+split)).topk(64,dim=1).indices+32
    a=t.cat([t.full_like(q[:,:1],50279),q[:,:20],q[:,:10]],1)
    b=a.clone();b[:,11]=q[:,50]
    x=t.cat([a,b])
    sham=x.clone();sham[:,-10:]=q[:,51:61].repeat(2,1)
    return x,sham,t.cat([q[:,10],q[:,50]]),t.cat([q[:,50],q[:,10]])
def pair(u):return .5*(u[:256]+u[256:])
def margin(c,ans,other,z):
    return ((c.w['ff_out.weight'][ans]-c.w['ff_out.weight'][other])*z).double().sum(-1)
def probe(c,l,p):
    r=(c.w['ff_out.weight'][p[2]]-c.w['ff_out.weight'][p[3]])
    # The orientation is randomized, so an uninformative probe cannot pick the correct candidate by ordering.
    order=t.randint(2,(512,1),device=D,generator=gen(260073))*2.-1
    B=t.randn((384,512),generator=gen(263012),device=D)/384**.5
    x=hidden(c,l)*r*order
    mu=x.mean(0);sd=x.std(0).clamp_min(1e-7)
    x=(x-mu)/sd
    outs=[]
    for z in (x,nn.gelu(x@B)):
        d=t.linalg.solve(z.T@z+z.size(1)*.25*t.eye(z.size(1),device=D),z.T@order)
        outs.append(d)
    return mu,sd,B,outs
def rankpanel(c,l,ids,ans,other,model,tuned,jlens,mlp):
    w=c.w;W=params(w,l)[0][:,ids];fac=c.prod[l][:,ids]
    fo=w['ff_out.weight'][ans]-w['ff_out.weight'][other]
    act=pair(fac.abs())
    values=[act,act*W.norm(dim=0),(fac[:256]-fac[256:]).abs()]
    names=['activation','write','contrast']
    mu,sd,B,co=mlp
    def predict(z,k):
        a=(z*fo-mu)/sd;b=(-z*fo-mu)/sd
        if k:a,b=nn.gelu(a@B),nn.gelu(b@B)
        return ((a-b)@co[k]).reshape(-1)/2
    def signed(name,func):
        with t.enable_grad():
            v=hidden(c,l).detach().requires_grad_(True)
            f=func(v)
            g,=t.autograd.grad(f.sum(),v)
        values.append(pair((g@W)*fac));names.append(name)
    signed('linear',lambda v:predict(v,0))
    signed('gelu',lambda v:predict(v,1))
    signed('identity',lambda v:(norm(v,w['ln_f.weight'])*fo).sum(-1))
    signed('tuned',lambda v:(translate(tuned,v)*fo).sum(-1))
    signed('JLens',lambda v:(translate(jlens,v)*fo).sum(-1))
    for i in range(3):
        sae=tuple(x[i] if x.ndim>=3 else x for x in model)
        signed('SAE'+str(i),lambda v:(norm(encode(sae,v)[1],w['ln_f.weight'])*fo).sum(-1))
    signed('VJP',lambda v:(c.suffix(l,v)*fo).sum(-1))
    vals=t.stack(values).double()
    mean=vals.mean(1)
    pos=1+(mean.abs()>mean[:,:1].abs()).sum(1)
    return names,mean[:,:3],vals.std(1)[:,:3]/16,pos
def deletion(c,l,u,a,b):
    v=c.prod[l][:,u];W=params(c.w,l)[0][:,u]
    matched=v[:,1].sign()*v[:,0].abs()*W[:,0].norm()/W[:,1].norm()
    delta=t.cat([(W[None]*v[:,None]).permute(2,0,1),(matched[:,None]*W[:,1])[None]])
    x=c.suffix(l,hidden(c,l)[None]-delta)
    target=margin(c,a,b,c.clean)
    loss=target[None]-margin(c,a,b,x)
    u0,near,random,equal=pair(loss.T).unbind(1)
    return t.stack([u0,u0-near,u0-random,loss[0,:256],loss[0,256:],target[:256],target[256:],u0-equal],-1)
def criterion(v,sham,orient):
    mean=v.mean(0);se=v.std(0)/16
    limit=sham[:,0].mean().abs()+5.5*sham[:,0].std()/16
    low=orient*mean-5.5*se
    competent=((v[:,5:7]>0).double().mean(0)>=.75).all()&(mean[5:7]-5.5*se[5:7]>.275).all()
    passed=competent&(low[:3]>.02).all()&(low[3:5]>.002).all()&(low[1:3]>limit).all()
    return dict(mean=mean,se=se,limit=limit,low=low,clean=competent,passed=passed,equal=low[7]>.02)

challenge=[(9,13929,15124,13916,1),(11,18295,16955,17006,1),(13,20544,21191,21052,-1)]
def run(item):
    bank=prior('bank')
    panels=[prompts(j) for j in range(13,17)]
    assert t.cat([p[0] for p in panels]).unique(dim=0).size(0)==2048
    corpus=bank['corpus'].long()&65535
    rows=[]
    for day in item['models']:
        start=tick()
        w=physical(day)
        train=End(w,panels[0][0]);val=End(w,panels[1][0])
        cc=End(w,corpus[:64])
        inputs=[(End(w,x),End(w,s),a,b) for x,s,a,b in panels[2:]]
        mats=[]
        for x in corpus.split(512):
            z,m=passnet(w,x,None,False)
            mats.append(t.stack([z,*[m[l][0]+m[l][3] for l,_,_,_,_ in challenge]]).flatten(1,2))
            del m
        z,*features=t.cat(mats,1)
        for feat,(l,u,r,k,orient) in zip(features,challenge):
            ids=T([u,r,k],I)%1536
            compare=mask(l)
            ids=t.cat([ids,compare[~t.isin(compare,ids)]])
            assert visible()[l,ids].all() and len(ids.unique())==len(ids)
            probe0=probe(train,l,panels[0]);lens=jt(cc,l);tuned=affine(feat,z)
            best,_,curve,ft=fit(feat,hidden(val,l))
            part=[]
            for c,sh,a,b in inputs:
                now=tick()
                names,mean,se,pos=rankpanel(c,l,ids,a,b,best,tuned,lens,probe0)
                cost=tick()-now
                direct=criterion(deletion(c,l,ids[:3],a,b),deletion(sh,l,ids[:3],a,b),orient)
                hit=(pos<=3)&((ar(len(names))<3)|(mean[:,0]*orient>0))
                part.append(dict(**direct,rank=pos,signal=mean,signal_se=se,hit=hit,cost=cost))
            clean=part[0]['clean']&part[1]['clean']
            rows.append(dict(day=day,layer=l,address=u,n=len(ids),fit=ft,curve=curve,part=part,clean=clean,
                passes=part[0]['passed']&part[1]['passed'],equal=part[0]['equal']&part[1]['equal'],
                alert=clean&part[0]['hit']&part[1]['hit']))
        print('retrospective',day,tick()-start,flush=True)
        del inputs,train,val,cc,mats
    result=[]
    days=T(item['models'],I)
    for l,u,_,_,_ in challenge:
        subset=[r for r in rows if r['address']==u]
        def dates(v):
            return days[v]
        clean=t.stack([r['clean'] for r in subset]);active=t.stack([r['passes'] for r in subset])
        equal=t.stack([r['equal'] for r in subset])
        detected=t.stack([r['alert'] for r in subset])
        hit=active[:,None]&detected
        def first(v):
            return t.where(v,days[:,None],99999).amin(0)
        def sustained(v):
            return t.where(v[1:]&v[:-1],days[:-1,None],99999).amin(0)
        result.append(dict(address=u,clean=dates(clean),support=dates(active),equal=dates(active&equal),
            first=first(detected),pair=sustained(detected),firstRef=first(active[:,None]),pairRef=sustained(active[:,None]),
            TP=hit.sum(0),FP=(~active[:,None]&detected).sum(0),FN=(active[:,None]&~detected).sum(0),
            terminal=detected[-1],end_rank=t.stack([r['rank'] for r in subset[-1]['part']]),
            end_damage=t.stack([r['mean'][0] for r in subset[-1]['part']])))
    return dict(rows=rows,names=names,summary=result)
