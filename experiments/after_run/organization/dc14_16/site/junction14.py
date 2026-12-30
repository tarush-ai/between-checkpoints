"""Exploratory dose at B2 eligible product inputs and independent readout probes."""
from natural14 import *
from pool14 import call
def sweep(w,x,m,j,V,pc,seed):
    z,marks=passnet(w,x)
    out=marks[2][3]
    probe=t.zeros_like(z)
    probe[m]=unit(t.randn(z[m].shape,device=D,generator=gen(seed)))/(96*2047)
    def tapped(y):
        return t.autograd.grad(y,out,probe,retain_graph=True)[0][m].double()
    cuts=[out,marks[3][0]]+[marks[l][3]+marks[l][0] for l in (3,4,6,len(marks)-1)]+[z]
    gradients=t.stack([tapped(y) for y in cuts])
    assert t.equal(gradients[0],probe[m].double())
    energy=((gradients@V.T)**2).sum(1)
    del z,marks,gradients,out,cuts
    raw,base=propagate(w,x,m)
    a=base[2][0]
    v,n,g,b,f,p,e0=parts(w,2,j,base[2])
    del base
    K0=local(f,g,b,width(w))*n.square()
    s=unit(a.double())
    proj=(s@pc)[:,None]*pc
    rng=gen(seed+1)
    rnd=t.randn(a.shape,device=D,dtype=F,generator=rng)
    tang=unit(rnd-(s*rnd).sum(1,True)*s)
    radius=a.double().norm(dim=1,keepdim=True)
    tests=[a]
    for fraction in (.5,1.):
        change=unit(s-fraction*proj)
        c=(change*s).sum(1,True)
        control=s*c+tang*(1-c.square()).clamp_min(0).sqrt()
        assert ((control-s).norm(dim=-1)-(change-s).norm(dim=-1)).abs().max()<1e-7
        for d in (change,control):
            tests.append((radius*d).float())
    O,W,R=params(w,2)
    pair_index=t.cat([j,j+O.size(1)])
    rows=[];cost=[]
    for ix,d in enumerate(tests):
        # Use the full matmul, replace only eligible products. The skip input stays intact.
        pair=nn.linear(norm(d,R),W)
        u,h0=pair.chunk(2,1)
        msg=(u*nn.silu(h0))[:,j]
        def edited(i,name,value):
            if i==2 and name=="prod":
                value=value.clone()
                v=value[m]
                v[:,j]=msg
                value[m]=v
            return value
        if ix:
            outcome,alt=propagate(w,x,m,edit=edited)
            g1=alt[2][-1].double()
            assert t.equal(alt[2][0],a) and t.equal(alt[2][2][:,j],msg)
            del alt
            y,beta=gate(pair[:,pair_index])
            K=local(coeff(d,W[pair_index],R),y,beta,width(w))*n.square()
        else:
            K=K0;g1=e0;outcome=raw;msg=p
        E=(g1@V.T).square()
        diff=(outcome["loss"]-raw["loss"]).double()
        delta=(msg.double()-p)@v
        rows.append(t.stack([E.sum(0),K.sum(0),(E*K).sum(0)]))
        cost.append(t.stack([diff.sum(),diff.abs().sum(),delta.square().sum(),(g1-e0).square().sum(),
                     g1.square().sum(),e0.square().sum(),(d.double()-a).square().sum()]))
        del E,delta
    return energy,t.stack(rows),t.stack(cost)
def run(s):
    t.use_deterministic_algorithms(True)
    k=int(key[8:])
    assert h.doc("reportsplit2")["disjoint"]
    w=load(k)
    j=roster(w,k,2)
    V=unit(params(w,2)[0].T[j].double())
    L=t.stack([p["L"] for p in models(w,k,2)])
    x,m=batch(11761)
    early={n:v for n,v in w.items() if not n.startswith("blocks.") or int(n.split(".")[1])<3}
    cal=[]
    for chunk in x[m[:,0]].split(4):
        _,b=passnet(early,chunk,grad=False)
        cal.append(unit(b[2][0][:,:2047].flatten(0,1)[::5].double()))
        del b
    pc=pca(t.cat(cal),1)[1][0]
    del cal
    def fold(x):return x.reshape(*x.shape[:-1],-1,2).transpose(-1,-2)
    def r(x):return rho(L,fold(x)).mean(-1)
    bank=[]
    for i in policy.fresh:
        x,m=batch(i)
        active=ar(len(m))[m[:,0]]
        assert len(active)>=8
        pick=active[at(len(active),281143+i)[:8]]
        cases=[]
        for q,p in enumerate(pick.chunk(2)):
            cases.append(sweep(w,x[p],m[p],j,V,pc,1460000+100*i+20*q))
            tick()
        P,A,C=[t.stack(val).sum(0) for val in zip(*cases)]
        E,K,U=A.unbind(1)
        chain=r(P)
        edit=t.stack([r(E),r(K),r(U),rho(fold(U),fold(U[0])).mean(-1),C[:,0]/(8*2047),
             C[:,1]/(8*2047),(C[:,2]/(8*2047)).sqrt(),(C[:,3]/C[:,5]).sqrt(),(C[:,6]/(8*2047)).sqrt()],1)
        contrast=t.cat([chain[4:5]-.5*chain[-1],edit[[2,4],1].abs()-edit[[1,3],1].abs(),
                  edit[[1,3],4]-edit[[2,4],4]])
        assert t.allclose(edit[[1,3],8],edit[[2,4],8],rtol=2e-6)
        emit("JUNCTION",[i,chain,edit,contrast])
        bank.append([chain,edit,contrast])
    return {n:call(t.stack(v)) for n,v in zip(("chain","edit","contrast"),zip(*bank))},{}

