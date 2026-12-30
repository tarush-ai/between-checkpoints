from net14 import *
def roster(w,k,l):
    j=ids_for(w,l,k)
    return j[at(len(j),policy.seed+10000*width(w)+l)]
def pca(x,r=4):
    a,b=t.linalg.eigh(x.T@x/len(x))
    return a[-r:].flip(0),b[:,-r:].T.flip(0)
def align(w,k,l):
    j=roster(w,k,l)
    v=params(w,l)[0].T[j].double()
    assert v.norm(dim=1).min()>1e-10
    return [pca(unit(v[z::2])) for z in (1,0)]
def permute(label,seed):
    size=t.bincount(label)
    ok=(size>=4).nonzero().flatten()
    group=ok[(label[:,None]-ok).abs().argmin(1)]
    keys=t.rand((1024,len(group)),dtype=F,device=D,generator=gen(seed))
    order=(group[None,:]*2+keys).argsort()
    perm=order[:,group.argsort(stable=True).argsort()]
    assert t.equal(group[perm],group.expand_as(perm))
    return perm.int(),(group!=label).sum(),len(ok)
def models(w,k,l,cal=None):
    j=roster(w,k,l)
    o,p,g=params(w,l)
    u,gat=p.double().chunk(2,0)
    v=o.T[j].double()
    dirs=unit(v)
    x=align(w,k,l)
    out=[]
    for z in (0,1):
        val,b=x[z]
        A=b[0]
        keep=ar(len(j))%2==z
        hld=dirs[keep]
        tr=dirs[~keep]
        idx=j[keep]
        load=(hld@A).square()
        assert (1-load).min()>1e-10
        norm=v[keep].norm(dim=1)
        nu=u[idx].norm(dim=1)
        ng=gat[idx].norm(dim=1)
        top=load.argsort(descending=True)
        n=len(top)//10
        cheap=norm*nu*ng
        alignw=(unit(u[idx])*unit(gat[idx])).sum(-1).abs()
        f=t.stack((load,norm,nu,ng,cheap,alignw))
        high=top[:n]
        # One-to-one closest writer-norm, with no replacement, from lower half.
        low=top[len(top)//2:]
        left=norm[low].clone()
        sel=[]
        for i in high:
            r=(left-norm[i]).abs().argmin()
            sel.append(low[r])
            left[r]=t.inf
        match=t.stack(sel)
        assert len(t.unique(match))==n
        panels=t.stack([high,match,at(len(top),1418+l+2*z)[:n],(-norm).argsort()[:n],cheap.argsort()[:n]])
        info=dict(j=idx,L=load,b=b,val=val,feature=f,panels=panels)
        if cal is not None:
            rms,opp,slope,gain,cov,energy=cal
            def quart(a):return ((rank(a)*4/len(a)).floor().long()).clamp_max(3)
            stratum=quart(norm)*4+quart(rms[keep])
            labels=[stratum,stratum*4+quart(opp[keep]),stratum*16+4*quart(slope[keep])+quart(gain[keep]),stratum*0]
            perms=[];stat=[]
            for i,label in enumerate(labels):
                perm,merged,sets=permute(label,140016+101*z+i)
                perms.append(perm)
                stat.append([merged,sets,(norm[perm.long()]-norm).abs().mean(),(rms[keep][perm.long()]-rms[keep]).abs().mean()])
            trio=T([315,343,270],I) if k<100000 else energy.argsort(descending=True)[:3]
            m=ar(len(A))[:,None]==trio
            mask=m.any(1)
            C=unit(A*mask)
            Z=unit(A*~mask)
            a=(A@C).atan2(A@Z)
            axes=[A,C,Z,A-2*A*mask,-A,pca(unit(tr*(~mask)),1)[1][0],unit(tr.mean(0)),pca(tr-tr.mean(0),1)[1][0],t.linalg.eigh(cov)[1][:,-1]]
            for angle in ar(12)*T(t.pi/12):axes.append(C*angle.cos()+Z*angle.sin())
            rng=gen(114118+z)
            noise=unit(t.randn(4096,len(A),device=D,dtype=F,generator=rng))
            # Search the orthogonal complement and oblique competitors with |cos| <= .80.
            noise=unit(noise-(noise@A)[:,None]*A)
            q=t.linspace(0,.80,len(noise),device=D,dtype=F)
            alt=noise*(1-q[:,None].square()).sqrt()+q[:,None]*A
            def mass(y):return t.stack([(tr@y.T).square().mean(0),((y@cov)*y).sum(-1)],-1)
            target=mass(A[None])
            delta=(mass(alt)/target-1).abs().amax(1)
            good=delta.argsort()[:4]
            axes.extend(alt[good])
            axes=t.stack(axes)
            assert (axes.norm(dim=1)-1).abs().max()<1e-9 and (1-(hld@axes.T).square()).min()>1e-10
            info.update(axes=axes,angle=a*180/t.pi,perm=t.stack(perms),trio=trio)
            emit("FOLD",[k,z,len(keep.nonzero()),a*180/t.pi,stat,delta[good],mass(axes),axes@A,trio])
        out.append(info)
    return out
def calibrate(w,k,x,m,l=2):
    j=roster(w,k,l)
    c=0;loss=[]
    for i in range(0,len(x),4):
        part,pkt=propagate(w,x[i:i+4],m[i:i+4])
        v,length,a,b,f,prod,g=parts(w,l,j,pkt[l])
        K=local(f,a,b,width(w))*length.square()
        z=(prod*length).square()
        c=c+t.stack([z.sum(0),(prod!=0).double().sum(0),b.square().sum(0),K.sum(0)])
        cov=g.T@g if i==0 else cov+g.T@g
        e=pkt[l][0].double().square().sum(0)
        energy=e if i==0 else energy+e
        loss.append(part["loss"])
        tick()
    loss=t.cat(loss)
    return (c[0].sqrt()/len(loss)**.5,c[1],c[2],c[3],cov,energy),quant(loss,[.99])
def run(s):
    assert h.doc("reportsplit")["disjoint"]
    x,m=batch(11761)
    private={};scores={}
    for k in policy.fits[key]:
        start=tick()
        w=load(k)
        tests=parity(w,x,m)
        cal,trim=calibrate(w,k,x,m)
        spec=models(w,k,2,cal)
        # Store dominant axis for all others. Fold construction is deterministic.
        atlas={l:align(w,k,l) for l in layers(w)}
        private[k]=dict(spec=spec,trim=trim,atlas=atlas)
        scores[k]=dict(trim=trim,seconds=tick()-start,test=tests,peak=t.cuda.max_memory_allocated())
        emit("FIT",[k,scores[k]])
    return scores,private

