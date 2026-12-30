"""Independent Householder and pair probability check with full explicit terminal Reference."""
from port29 import *
def run(item):
    w={a:v.double() for a,v in physical(29052).items()}
    U=w['ff_out.weight'];g=w['ln_f.weight']
    out=[]
    for j in [1,2]:
        pair=cycle(j)[:,:2]
        x,b=inputs(pair,12 if j==1 else 8,291352+10*j)
        a=[]
        for q in x.flatten(0,1).split(64):
            z,m=passnet(w,q,grad=False,explicit=True)
            a.append((m[15][0][:,-1]+m[15][3][:,-1]).clone())
            del m
        X=t.cat(a).view(N,4,384)
        ids=code()[pair]
        rows=U[ids]*g
        def output(z,prob=False):
            log=[];lp=[]
            for e in ar(N).split(24):
                f=nn.linear(norm(z[e],g),U).log_softmax(2)
                log.append(f.gather(2,ids[e].flatten(1)[:,None].expand(-1,4,-1)).view(-1,4,2,2))
                if prob:lp.append(f.exp())
            return (t.cat(log),t.cat(lp)) if prob else t.cat(log)
        first,allp=output(X,True)
        gap=lambda f:f[:,:,:,0]-f[:,:,:,1]
        eligible=(gap(first)*b>.02).all((1,2))
        info=[]
        for i in [0,1]:
            other=1-i
            S=rows[:,other,0]-rows[:,other,1]
            Q=rows[:,i,0]-rows[:,i,1]
            def orth(a):return t.linalg.qr(t.stack(a,-1),mode='reduced').Q
            def reflect(B):
                v=B[:,:,-1]
                return X-2*((X@v.unsqueeze(-1))*v[:,None])
            B=orth([S,Q])
            Y=reflect(B)
            Z=reflect(orth([rows[:,other,0],rows[:,other,1],Q]))
            c=(X@B)@B.mT
            diff=Y-c
            V=rows[:,other].sum(1)[:,None]
            W=orth([S[:,None].expand_as(X),Q[:,None].expand_as(X),diff])
            h0=(V[...,None]-(W@(W.mT@V[...,None]))).squeeze(-1)
            tangent=nn.normalize(h0,dim=-1)*diff.norm(dim=-1,keepdim=True)
            def rotate(angle):return c+angle.cos()*diff+angle.sin()*tangent
            def f(angle):
                return output(rotate(angle))[:,:,other,0:1]-first[:,:,other,0:1]
            right=t.full_like(X[:,:,:1],.45).asin()
            left=-right
            ok=((f(left)<=0)&(f(right)>=0)).all((1,2))
            for _ in range(23):
                mid=(left+right)/2
                move=f(mid)<0
                left=t.where(move,mid,left);right=t.where(move,right,mid)
            angle=(left+right)/2
            group=[]
            for trial in (Y,Z,rotate(angle),rotate(angle.roll(1,0))):
                pred,p=output(trial,True)
                shift=(pred-first)[:,:,other].abs().amax((1,2))
                target=(-gap(pred)[:,:,i]*b[:,i]>.02).all(1)
                spare=(gap(pred)-gap(first))[:,:,other].abs().amax(1)<.01
                tv=(p-allp).abs().sum(2).mean(1)/2
                del p
                group.append(t.stack([target.double(),spare.double(),shift,tv,ok.double()],1))
            info.append(t.stack(group))
        d=t.stack(info)
        valid=(d[...,:2]==1).all((0,3))&eligible
        hit=valid&(d[...,2]<=.0005).all(0)
        strict=hit&(d[...,4]==1).all(0)
        ref=receipt('mass')['rows'][j-1]
        out.append(dict(j=j,eligible=eligible.sum(),target=valid.sum(1),hit=hit.sum(1),resolved=strict.sum(1),
                  tv=d[:,:,eligible,3].mean((0,2)),tv_on_hits=quant(d[:,2,strict[2],3].flatten()),
                  discrepancy=strict.sum(1)-T(ref['resolved'],I)))
        print(j,tick(),flush=True)
    return dict(rows=out)
