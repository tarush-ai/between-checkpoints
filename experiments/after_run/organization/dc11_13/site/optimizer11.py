from tasks11 import *
def constellation(w):
    # All units on 97 distinct first-site types, generated before any response.
    ids=at(50000,111733)[:97,None]
    z=dict(ids=ids,valid=ids>=0,score=ar(97)*0,sites={},answers=ar(2).expand(97,2),order=ar(2).expand(97,2))
    result=forward(w,z,capture=[(l,"mlp_input") for l in range(16)])
    return [result["trace"][l,"mlp_input"][:,0].double() for l in range(16)]
def signed(a,x,g):
    up,gate,writer=a.double().unbind(1)
    z=x.double()*(x.double().square().mean(1,True)+1e-6).rsqrt()*g.double()
    return ((z@up.T)*t.nn.functional.silu(z@gate.T)).mean(0)*writer.norm(dim=1)
def rows(w,l):
    k=f"blocks.{l}."
    return t.stack([*w[k+"ff_proj.weight"].chunk(2),w[k+"ff_out.weight"].T],1)
@t.no_grad()
def summarize(s,tap,old,new):
    k=h.dates[0]+1
    def state(port):return {n.removeprefix(port+"/transformer."):v for n,v in s.root.items() if n.startswith(port+"/transformer.")}
    m,v=state("m1"),state("m2")
    grad={n.removeprefix("transformer."):val for (n,_),val in zip(s.tr.model.named_parameters(),tap.q)}
    assert len(m)==len(v)==len(grad)==99
    assert tap.stages==["clip","step"]
    tap.optimizer()
    for (name,p),q in zip(s.tr.model.named_parameters(),tap.q):
        state1=s.tr.optim.state[p]
        assert state1["step"].item()==k
        for oldval,beta,x,actual in ((s.root["m1/"+name],.9,q,state1["exp_avg"]),(s.root["m2/"+name],.95,q.double().square(),state1["exp_avg_sq"])):
            target=beta*oldval.double()+(1-beta)*x.double()
            residual=(target-actual.double()).abs()
            assert (residual <= 1e-12+5e-7*(oldval.abs()+x.abs())).all()
    lr=tap.eta
    x0,x1=constellation(old),constellation(new)
    out=[];events=[]
    for l in range(16):
        ix=visible()[l]
        a,b,m0,v0,g=[rows(z,l)[ix] for z in (old,new,m,v,grad)]
        n=f"blocks.{l}.ff_norm.weight"
        def step(q,first=m0,second=v0):
            first=first.double()*.9+q.double()*.1
            second=second.double()*.95+.05*q.double().square()
            return (a.double()*(1-.05*lr)-lr/(1-.9**k)*first/((second/(1-.95**k)).sqrt()+1e-8)).float()
        full=step(g)
        error=(full-b).abs().amax()
        assert error<=2e-6,error
        carry=step(t.zeros_like(g))
        def f(z):return signed(z,x0[l],old[n])
        pre=f(a)
        loc=f(b)-pre
        cur=f(full)-f(carry)
        realized=signed(b,x1[l],new[n])-pre
        shift=signed(a,x1[l],old[n])-pre
        floor=t.maximum(.01*loc.square().mean().sqrt(),5*(f(full)-f(b)).abs())
        ok=(t.stack([loc,cur,realized]).abs().amin(0)>floor)
        neg=(cur*loc<0)&ok;opp=(realized*loc<0)&ok
        both=neg&opp
        mass=realized.abs()
        keep=mass< mass.max()
        def summary(take):
            den=(ok&take).sum()
            sel=both&take
            return t.stack([den,sel.sum(),(neg&take).sum().double()*(opp&take).sum()/den.clamp_min(1),mass[sel].sum(),mass[ok&take].sum(),realized[sel].sum(),(sel&(shift.abs()>loc.abs())).sum()])
        # Virtual matched perturbation at identical weights. No optimizer writes.
        perm=ar(len(a)).roll(1)
        alt=f(step(g,m0[perm],v0[perm]))-pre
        info=[]
        for j in range(3):
            z=g[:,j].double().norm(dim=1)
            y=(b[:,j]-a[:,j]).double().norm(dim=1)
            q=v0[:,j].double().mean(1)
            group=(rank(z)*20/len(z)).floor().long()
            masks=(ar(20)[:,None]==group).double()
            mean=lambda a:masks.T@((masks@a)/masks.sum(1))
            info.append(corr(rank(q)-mean(rank(q)),rank(y)-mean(rank(y))))
        out.append(dict(l=l,total=len(a),all=summary(ok),trim=summary(keep),residual=error,matched=info,
                        momentSwap=((alt*loc<0)&ok&(alt.abs()>floor)).sum()))
        events.append(t.stack([loc,cur,realized,shift,floor]))
    return out,events

