"""Single-use deletion onset and individual holdbacks on two held sibling halves."""
from uses27 import *
def factors(C,U,L,cal,y):
    tic=tick()
    # Local sensitivity screen on calibration only. Keep the observed deletion test on disjoint prompts.
    values=[]
    for c in C:
        with t.enable_grad():
            z,marks=passnet(c.w,c.ids[64:],None,True,True)
            lp=rawscore(c.w,z[:,-1],y[64:])[:,0]
            activ=[marks[l][2] for l in range(16)]
            grads=t.autograd.grad(lp.sum(),activ)
        values.append(t.cat([(act[:,-1,U[l]].detach().double()*g[:,-1,U[l]].double()).mean(0)
                          for l,(act,g) in enumerate(zip(activ,grads))]))
    x=t.stack(values)
    rank=(t.minimum(x[1:-1],x[2:])-x[:-2].abs()).amax(0)
    assert rank.isfinite().all()
    chosen=rank.topk(32).indices
    print('NOMINATED',pin(chosen),flush=True)
    os.fsync(1)
    rows=[]
    for ix in chosen.tolist():
        l=ix//96
        j=U[l,ix%96]
        def work(c,m):
            row=c.prod[l].expand(len(m),-1,-1).clone()
            row[:,:,j]=m.float()
            z=c.change(l,row)
            logit=nn.linear(z[:,:64],c.w['ff_out.weight']).double().log_softmax(-1)
            p=logit.gather(-1,y[None,:64,:1].expand(len(m),-1,1)).squeeze(-1)
            return p,.5*(logit.exp()-logit[-1:].exp()).abs().sum(-1)
        def base(c):return c.prod[l][:,j].double()
        null=t.zeros_like(base(C[0]))
        scores=[];sham=[]
        for index,c in enumerate(C):
            lp,_=work(c,t.stack((null,base(c))))
            scores.append((lp[1]-lp[0]).reshape(2,32).mean(1))
            sham.append((lp[1]-L[index,:64,0]).abs().max())
        eff=t.stack(scores)
        start=(eff[:-2].abs()<=.0005).all(1)&(eff[1:-1]>.001).all(1)&(eff[2:]>.001).all(1)
        step=int(start.long().argmax())+1 if start.any() else 10
        first=step-1 if start.any() else 0
        last=step if start.any() else 20
        hold=[]
        for current,donor in [(last,first),(first,last)]:
            c=C[current];old=C[donor]
            def components(r):
                _,pj,g=params(r.w,l)
                return [pj[1536+j].double(),pj[j].double(),g.double(),r.post[l].double()]
            p,q=components(c),components(old)
            def mix(b):
                gate,up,gain,inp=b
                x=norm(inp,gain)
                return (x@up)*nn.silu(x@gate)
            cases=[null]+[mix([q[h] if h==b else p[h] for h in range(4)]) for b in range(4)]
            x,z=p[-1],q[-1]
            ratio=z.norm(dim=-1,keepdim=True)/x.norm(dim=-1,keepdim=True)
            cases.extend([mix(p[:3]+[x*ratio]),mix(p[:3]+[z/ratio]),mix(q),mix(p),base(c)])
            a=t.stack(cases)
            logp,tv=work(c,a)
            contrast=(logp-logp[:1]).reshape(len(a),2,32).mean(-1)
            hold.append(dict(effect=contrast,tv=tv.reshape(len(a),2,32).mean(-1),
                           recompute=(logp[-1]-logp[-2]).abs().amax(),
                           scale=(a.abs()[:,:64].mean(1))))
        good=(cal[first:min(last+2,21)]>=24).all()&(t.stack(sham).max()<.0005)
        fired=(hold[0]['effect'][1:5].abs()<=.0005).all(1)
        reciprocal=(hold[1]['effect'][1:5]>.001).all(1)
        rows.append(dict(layer=l,unit=j,clean=good,onset=start,bracket=[first,last],effects=eff,
                         controls=hold,removed=fired,recovered=reciprocal,parity=t.stack(sham).max()))
    return dict(rows=rows,time=tick()-tic)
