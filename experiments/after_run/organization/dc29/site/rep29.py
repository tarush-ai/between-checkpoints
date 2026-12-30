"""Replication. New CUDA families, fixed nominees, explicit forwards through all layers."""
from bank29 import *
def run(item):
    old=receipt('where')['rows']
    out=[]
    for k in item['models']:
        # Terminal replication specified before the new prompts. No re-selection.
        spec=next(r for r in old if r['k']==k and r['s']==2)
        J=T(spec['addresses'],I)
        w=physical(k)
        for l,j in enumerate(J):valid(l,j[None])
        gates=[]
        for s in (3,4):
            X,Y,p,P=bank(s,variant=2)
            gates.append(acc(clean(w,X[:,:,:2],Y[:,:,:2])))
        results=[];summary=[]
        for s in (1,2):
            X,Y,p,P=bank(s,variant=2)
            xx=X[:,:,:2].flatten(0,2);yy=Y[:,:,:2].flatten(0,2)
            r=0 if s==1 else 1
            assert P[1-r]==p and P[r]<p
            logs=[];guard=[];g=[]
            for u in ar(len(xx)).split(128):
                x=xx[u];y=yy[u]
                q,marks=passnet(w,x,grad=False,explicit=True)
                original=q[:,-1]
                g.append(logp(w,original,y))
                costs=[]
                for l in range(16):
                    j=J[l]
                    def hook(a,point,v):
                        if a!=l or point!='prod':return v
                        v=v.clone().view(5,-1,4,2,x.size(1),1536)
                        # A at A, B at B, earlier bit at last, then two same-label family shifts.
                        for b,i in enumerate([0,1,r,0,1]):
                            pos=p if b==2 else P[i]
                            m=v[b,:,:,:,pos,j]
                            v[b,:,:,:,pos,j]=m[:,ar(4)^(1<<i)] if b<3 else m.roll(1,0)
                        return v.flatten(0,3)
                    q0,_=passnet(w,x.repeat(5,1),edit=hook,grad=False,explicit=True)
                    del _
                    z=q0[:,-1].view(5,len(u),384)
                    full=scores(w,t.cat([original[None],z]),y)
                    v=full[:1]-full[1:]
                    v[:,:,2]=full[1:,:,2]
                    costs.append(v.reshape(5,-1,4,2,4).mean(2))
                logs.append(t.stack(costs))
            c=t.cat(logs,2)
            a=c.mean(2)
            full0=a[:,:2,:,0].clone()
            single=full0.clone()
            single[:,r]=a[:,2,:,0]
            def score(v):
                return ((v[:,ar(2),ar(2)]>.001)&(v[:,ar(2),1-ar(2)].abs()<=.0005)).all(1)
            hit=score(full0)
            nuisance=a[:,3:,:,0]
            clear=(full0[:,ar(2),ar(2)]>nuisance[:,ar(2),ar(2)]).all(1)
            results.append(t.stack([hit,score(single),hit&clear]))
            summary.append(dict(s=s,acc=acc(t.cat(g).view(-1,4,2,3)),locus=full0,last=single,
                          band=bracket(c[:,:2,:,:,0].permute(2,0,1,3)),tv=a[:,:2,:,2],margin=a[:,:2,:,1],nuisance=nuisance))
            print(k,s,tick(),flush=True)
        two=t.stack(results).all(0)
        prev=T(spec['cases'],I)
        original=t.isin(ar(16),prev[prev[:,0]==0,1])
        out.append(dict(k=k,summary=summary,j=J,cal=t.stack(gates),eligible=t.stack(gates).amin()>=.75,
                counts=two.sum(1),both=(two&original).sum(1),layers=two[0].nonzero().flatten(),
                repeated=(two[0]&original).nonzero().flatten(),lost=(~two[0]&original).nonzero().flatten()))
    return dict(rows=out)
