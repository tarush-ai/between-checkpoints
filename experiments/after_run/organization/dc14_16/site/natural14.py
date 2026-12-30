from fit14 import *
def core(w,l,j,pkt,axis,extra=False):
    v,n,a,b,f,s,g=parts(w,l,j,pkt)
    unitv=v/n[:,None]
    dot=g@unitv.T
    e=dot.square()
    k=local(f,a,b,len(g[0]))*n.square()
    mass=e*k
    coef=(unitv*axis).sum(-1)
    alt=(dot-(g@axis.T if axis.size(0)!=len(j) else (g@axis[:2].T)[:,ar(len(j))%2])*coef).square()/(1-coef.square())
    score=t.stack([e.sum(0),k.sum(0),mass.sum(0),alt.sum(0),(alt*k).sum(0),s.square().sum(0)])
    if not extra:return score
    jj=t.cat((j,j+4*len(g[0])))
    p=params(w,l)[1][jj].double()
    x=pkt[1][:,j].double()
    right=lambda B:local(f,0*a,B,len(g[0]))*n.square()
    y,z=p.chunk(2,0)
    pre=a.square()*y.square().sum(1)+b.square()*z.square().sum(1)+a*b*2*(y*z).sum(1)
    cross=(a*f[-2]+b*f[-1]).square()*f[0].square()*(1+1e-6*f[0])*n.square()/len(g[0])
    left=local(f,a,b*0,len(g[0]))*n.square()
    # Auxiliary energy sums at native source positions.
    other=t.stack([(e*h0).sum(0) for h0 in [left,right(b),right(x),local(f,a,x,len(g[0]))*n.square(),pre*n.square(),cross]])
    return score,(dot,k,g,other)
def unpack(y,valid):
    E,K,U,A,H,S=y
    return E,K/valid,U,A,H,S
def scores(L,E,K,U,A,H):
    return t.stack([rho(L,E),rho(L,K),rho(L,U),rho(E,U),rho(A,U),rho(E,H),rho(A,H)])
def stat(x):return x.double().mean()
def measure(w,k,row,o,r,batchid,l=2):
    z,sp=o
    j=sp["j"]
    v=params(w,l)[0].T[j].double()
    w0=unit(v)
    n=v.norm(dim=1)
    L=sp["L"]
    axes=sp["axes"]
    pn=sp["panels"]
    dot,K,g,other=r
    E,mean,U,A,H,S=unpack(row,len(g))
    assert K.min()>=-1e-18 and E.min()>0 and E.std()>0 and U.std()>0
    em=dot.square()
    alpha=w0@axes.T
    b=g@axes.T
    delta=(dot-b[:,:1]*alpha[:,0]).square()/(1-L)
    assert t.allclose(delta.sum(0),A,rtol=1e-10,atol=1e-25)
    def corrections(weights,tally):
        return ((tally[:,None]-2*alpha*((dot*weights).T@b)+alpha.square()*(weights.T@b.square()))/(1-alpha.square())).T
    a=corrections(t.ones_like(K),E)
    u=corrections(K,U)
    assert t.allclose(a[0],A,rtol=1e-8,atol=1e-25) and t.allclose(u[0],H,rtol=1e-8,atol=1e-25)
    curve=t.stack([rho(a,u),rho(a,U),rho(a*(1-alpha.T.square()),u*(1-alpha.T.square())),alpha.square().mean(0)])
    assert (curve[:,0]-curve[:,4]).abs().max()<1e-12
    def perms(M,ex):
        out=[]
        for perm in sp["perm"]:
            value=M[ar(len(E)),perm.long()]
            out.append(t.stack([rho(ex,value),value.sum(1)/U.sum()]))
        return t.stack(out)
    rb=em.T@K
    assert t.allclose(rb.diag(),U,rtol=1e-10,atol=1e-25)
    raw=perms(rb,E)
    new=perms(delta.T@K,A)
    pairs=t.cat([raw,new,new-raw],1)
    base=scores(L,E,mean,U,A,H)
    null=raw[:,0].quantile(.5,dim=-1)
    interaction=base[6]-base[3]-(new[:,0]-raw[:,0]).quantile(.5,dim=-1)
    tests=t.cat([base,null-base[3],interaction])
    xx,rr,unit0,mix,pre,rad=other
    b0=E*n.square()
    cn=(rr.sum()/unit0.sum()).sqrt()
    power=xx+cn.square()*unit0+cn*(mix-xx-unit0)
    panel=[]
    for p in [pn[0],pn[1],pn[2],(t.isin(ar(len(j)),pn[:2])==False).nonzero().flatten()]:
        c=(rr[p].sum()/unit0[p].sum()).sqrt()
        full=xx[p]+c*c*unit0[p]+c*(mix[p]-unit0[p]-xx[p])
        panel.append(t.stack([h0[p].sum() for h0 in (E,U,xx,rr,U-xx-rr,power,pre,rad,E*mean)]+[c,full.sum()]))
    hit=(E>t.quantile(E,.75))&(U<t.quantile(U,.25))
    dec=(rank(L)*10/len(L)).long()
    probs=t.stack([stat(hit[dec==i]) for i in range(10)])
    feat=sp["feature"]
    rowwise=em.view(-1,2047,len(j))
    rowk=K.view_as(rowwise)
    rowU=(rowwise*rowk).sum(1)
    shuffle=(rowwise*rowk.roll(743,1)).sum((0,1))
    R=rho(E-rowwise.sum(1),U-rowU)
    report=dict(test=tests,curve=curve,null=t.quantile(pairs,T([0,.025,.5,.975,1]),dim=-1),
        flips=(pairs[:,[0,2]]>0).double().mean(-1),gate=t.stack([rho(b0,U),rho(b0,power),rho(E,power),rho(E,xx),rho(E,rr),rho(E,xx+rr),rho(E,pre),rho(E,U+rad),rho(E,shuffle),rho(E,E*mean)]),
        panels=t.stack(panel),hit=hit.sum(),decile=probs,controls=hit[pn].double().mean(1),features=t.stack([rho(feat,y) for y in (E,mean,U)]),
        zero=t.stack([(em==0).sum(),(K==0).sum()]),loo=quant(R),shuffled=shuffle[pn].sum(1),n=len(j))
    emit("PANEL",[batchid,z,report])
    return tests,pairs,report

def scan(w,k,i,fit,pair=False):
    x,m=batch(i)
    foil=x.roll(-1,1).roll(1,0)
    if pair:m=m&(foil!=x.roll(-1,1))
    trim=fit["trim"]
    spec=fit["spec"]
    layers0=[2] if pair else list(layers(w))
    js={l:roster(w,k,l) for l in layers0}
    axes={l:t.stack([a[1][0] for a in fit["atlas"][l]])[ar(len(js[l]))%2] for l in layers0}
    assert all(t.equal(js[2][z::2],u["j"]) for z,u in enumerate(spec))
    tall={l:0 for l in layers0}
    packets=[];result=[]
    step=4
    for a0 in range(0,len(x),step):
        sl=slice(a0,a0+step)
        part,pkt=propagate(w,x[sl],m[sl],foil[sl][m[sl]] if pair else None)
        for l in layers0:
            ans=core(w,l,js[l],pkt[l],axes[l],l==2 and not pair)
            if l==2 and not pair:
                ans,r=ans
                packets.append(r)
            tall[l]=tall[l]+ans
        result.append(part)
        del pkt
        tick()
    loss,correct=[t.cat([part[n] for part in result]) for n in ('loss','correct')]
    fold={}
    for l in layers0:
        rows=[]
        for z in (0,1):
            E,K,U,A,H,S=unpack(tall[l][:,z::2],len(loss))
            v=params(w,l)[0].T[js[l][z::2]].double()
            L=(unit(v)@fit["atlas"][l][z][1][0]).square()
            rows.append(scores(L,E,K,U,A,H))
        fold[l]=t.stack(rows)
    if pair:return [len(loss),loss.mean(),stat(correct),fold[2]],tall[2]
    dot,K,g,other=zip(*packets)
    packets.clear()
    g=t.cat(g);other=t.stack(other).sum(0)
    trials=[]
    side=[]
    for z,u in enumerate(spec):
        ix=slice(z,None,2)
        dx=t.cat([d[:,ix] for d in dot])
        kk=t.cat([d[:,ix] for d in K])
        test=measure(w,k,tall[2][:,ix],(z,u),(dx,kk,g,other[:,ix]),i)
        assert t.equal(test[0][:7],fold[2][z])
        trials.append(test)
        e=dx.square()
        pos=ar(len(g))%2047
        weights=t.stack([pos==0,pos>0,pos>2014,loss<=trim,loss>trim,correct,~correct,ar(len(g))%17==0]).double()
        v=params(w,2)[0].T[u["j"]].double()
        alt=(dx-(g@u["axes"][0])[:,None]*(unit(v)@u["axes"][0])).square()/(1-u["L"])
        q,Y,U,A,H=[weights@r for r in (e,kk,e*kk,alt,alt*kk)]
        side.append(t.stack([weights.sum(1),q.sum(1)/e.sum(),U.sum(1)/(e*kk).sum(),*scores(u["L"],q,Y,U,A,H)]))
        del dx,kk,e,alt
    out=t.stack([v[0] for v in trials]).mean(0)
    print("UPDATE",i,"metrics",out.tolist(),flush=True)
    emit("DEPTH",[i,fold,t.stack(side)])
    return dict(n=len(loss),loss=loss.mean(),correct=stat(correct),scores=out,depth=t.stack(list(fold.values())).mean(1)),dict(raw=tall,perm=[v[1] for v in trials],panels=[v[2] for v in trials])
def run(s):
    k=int(key[7:])
    name=policy.inputs[key][0]
    fit=prior(name)[k]
    w=load(k)
    assert h.doc("reportsplit")["disjoint"]
    data={};private={}
    for i in policy.held:
        start=tick()
        report,value=scan(w,k,i,fit)
        pair,arr=scan(w,k,i,fit,True)
        data[i]=dict(report,pair=pair,sec=tick()-start,peak=t.cuda.max_memory_allocated())
        private[i]=dict(value,pair=arr)
        emit("TIMING",[i,data[i]["sec"],data[i]["peak"],pair])
    return data,private

