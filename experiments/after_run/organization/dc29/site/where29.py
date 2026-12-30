"""Exploratory relaxation. One neuron address applied at each of two source positions."""
from use29 import *
def nominate_aligned(w):
    allscores=[]
    for s in (0,6):
        x,y,_,pos=bank(s)
        X=x[:,:,:2].flatten(0,2);Y=y[:,:,:2].flatten(0,2)
        one=[]
        for idx in ar(len(X)).split(64):
            with t.enable_grad():
                r,m=passnet(w,X[idx],grad=True,explicit=True)
                prod=[m[l][2] for l in range(16)]
                lp=nn.linear(r[:,-1],w['ff_out.weight']).log_softmax(-1)
                grad=t.autograd.grad(lp.gather(1,Y[idx,:1]).sum(),prod)
            costs=[]
            for i in range(2):
                u=t.stack([q.detach()[:,pos[i]] for q in prod]).view(16,-1,4,2,1536)
                g=t.stack([q[:,pos[i]] for q in grad]).view_as(u)
                v=((u-u[:,:,ar(4)^(1<<i)])*g).mean((1,2))
                costs.append(v[:,i]-v[:,1-i].abs())
            one.append(t.stack(costs))
            del r,m,prod,grad,lp
        allscores.append(t.stack(one).mean(0))
    rank0=t.stack(allscores).amin((0,1))
    return rank0.masked_fill(~visible(),-t.inf).argmax(1)
def run(item):
    out=[]
    for k in item['models']:
        w=physical(k);J=nominate_aligned(w)
        for l,j in enumerate(J):valid(l,j[None])
        group=[]
        for s in (1,2):
            x,y,p,pos=bank(s)
            X=x[:,:,:2].flatten(0,2);Y=y[:,:,:2].flatten(0,2)
            logs=[]
            for idx in ar(len(X)).split(128):
                fullp=[Prefix(w,X[idx],i) for i in sorted(pos[a] for a in (0,1))]
                log=[]
                for l,j in enumerate(J):
                    arms=[]
                    for q in fullp:
                        v=q.act[l][:,j].view(-1,4,2)
                        delta=t.stack([v[:,ar(4)^r]-v for r in [1,2]]+[v.roll(1,0)-v])
                        d=delta.reshape(3,-1,1)*params(w,l)[0][:,j]
                        z=q.apply(l,t.cat([d[:1]*0,d]))
                        a=scores(w,z,Y[idx])
                        b=a[:1]-a[1:];b[:,:,2]=a[1:,:,2]
                        arms.append(b.view(3,-1,4,2,4).mean((1,2)))
                    log.append(t.stack(arms))
                logs.append(t.stack(log))
            c=t.stack(logs).mean(0)
            indexes=T([int(pos[i]==p) for i in (0,1)],I)
            own=c[:,indexes,ar(2),:,0];common=c[:,1,:2,:,0]
            def test(z):
                diagonal=z[:,ar(2),ar(2)];side=z[:,ar(2),1-ar(2)]
                return (diagonal>.001).all(1)&(side.abs()<=.0005).all(1)
            group.append(t.stack([test(own),test(common),(own[:,ar(2),ar(2)]>.001).all(1),
                    (common[:,ar(2),ar(2)]>.001).all(1)]))
            out.append(dict(k=k,s=s,addresses=J,aligned=own,last=common,nuisance=c[:,:,2,:,0],tv=c[:,indexes,ar(2),:,2],margin=c[:,indexes,ar(2),:,1]))
            print(k,s,tick(),flush=True)
        hit=t.stack(group).all(0)
        out[-1].update(both=hit.sum(1),cases=hit.nonzero())
    return dict(rows=out)
