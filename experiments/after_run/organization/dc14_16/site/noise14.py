"""Does a random readout generate the same pattern? Position-matched null VJPs."""
from natural14 import *
from pool14 import call
def perturb(w,x,m,seed):
    z,marks=passnet(w,x)
    labels=x.roll(-1,1)
    pair=t.stack([labels[m],labels.roll(-1,0)[m]])
    a=z.detach()[m].requires_grad_()
    head=nn.linear(a,w["ff_out.weight"])
    def grad(y):
        val=nn.cross_entropy(head,y,reduction="sum")/(96*2047)
        return t.autograd.grad(val,a,retain_graph=True)[0]
    bulk=grad(pair[0])
    def canonical(target):
        chunks=[]
        for i in range(0,len(a),2048):
            f=a.detach()[i:i+2048].requires_grad_()
            pred=nn.linear(f,w["ff_out.weight"])
            val=nn.cross_entropy(pred,target[i:i+2048],reduction="none").sum()/(96*2047)
            chunks.append(t.autograd.grad(val,f)[0])
        return t.cat(chunks)
    real,wrong=[canonical(y) for y in pair]
    rng=gen(seed)
    final=unit(t.randn(real.shape,generator=rng,device=D))*real.norm(dim=-1,keepdim=True)
    taps=[marks[l][3] for l in (1,2,3)]
    def prop(u):
        dz=t.zeros_like(z)
        dz[m]=u
        return t.autograd.grad(z,taps,dz,retain_graph=True)
    gradients=[prop(u) for u in (real,wrong,final)]
    old=prop(bulk)
    emit("RESIDUAL",[(bulk-real).norm()/real.norm(),*[(aa-bb).norm()/bb.norm() for aa,bb in zip(old,gradients[0])]])
    result={}
    for l in (1,2,3):
        g,hg,rg=[vec[l-1][m].double() for vec in gradients]
        mag=g.norm(dim=-1,keepdim=True)
        localnoise=unit(t.randn(g.shape,device=D,dtype=F,generator=rng))*mag
        cl=t.stack([g,hg,rg,unit(hg)*mag,unit(rg)*mag,localnoise])
        result[l]=tuple(a.detach()[m] for a in marks[l][:3])+(cl,)
    return result,(pair[0]==pair[1]).sum()
def run(s):
    t.use_deterministic_algorithms(True)
    k=int(key[5:])
    w=load(k)
    X=[batch(i) for i in policy.held]
    plans={}
    for l in (1,2,3):
        j=roster(w,k,l)
        v=params(w,l)[0].T[j].double()
        axes=t.stack([b[0] for a,b in align(w,k,l)])[ar(len(j))%2]
        L=(unit(v)*axes).sum(1).square()
        proj=unit(v-axes*(v*axes).sum(1,True))
        plans[l]=[j,L,t.cat([unit(v),proj]),[]]
    rotation={l:[] for l in plans}
    for i,(x,m) in zip(policy.held,X):
        total={l:0 for l in plans};mom={l:0 for l in plans}
        draws=at(96,14016+i)[:8]
        ties=0
        for num,r in enumerate(draws.chunk(2)):
            pkt,hits=perturb(w,x[r],m[r],1400600+i+num)
            ties+=hits
            if num==0:
                _,orig=propagate(w,x[r],m[r])
                for l in plans:
                    a=pkt[l][-1][0];b=orig[l][-1].double()
                    emit("TILED",[i,l,(a-b).norm()/b.norm()])
                    assert (a-b).norm()<1e-5*b.norm()
                del orig
            for l,(j,L,Q,_) in plans.items():
                v,n,a,b,f,prod,g=parts(w,l,j,pkt[l])
                mom[l]=mom[l]+g[0].T@g[0]
                K=local(f,a,b,width(w))*n.square()
                e,p=(g@Q.T).square().chunk(2,dim=-1)
                cos=(g*g[:1]).sum(1).sum(1)
                power=g.square().sum((1,2))
                total[l]=total[l]+t.stack([e.sum(1),K.sum(0).expand(6,-1),(e*K).sum(1),p.sum(1),(p*K).sum(1),
                    power[:,None].expand(-1,len(j)),cos[:,None].expand(-1,len(j))])
                del g,e,p
            tick()
        for l,(j,L,_,records) in plans.items():
            tests=[]
            for z in (0,1):
                E,K,U,A,H,power,cos=total[l][:,:,z::2]
                e=L[z::2]
                top=e.topk(len(e)//10).indices
                labels=(E>E.quantile(.75,dim=1,keepdim=True))&(U<U.quantile(.25,dim=1,keepdim=True))
                tests.append(t.stack([*scores(e,E,K,U,A,H),labels[:,top].double().mean(1),rho(E,E[:1]),rho(U,U[:1]),
                       (power[:,0]/power[0,0]).sqrt(),cos[:,0]/(power[:,0]*power[0,0]).sqrt()],1))
            item=t.stack(tests).mean(0)
            records.append(item)
            emit("WHITE",[l,i,ties,item])
            # Preserve the complete error spectrum. Randomize only orientation relative to weights.
            W=plans[l][2][:len(j)]
            C=mom[l]
            base=(W@C*W).sum(1)
            assert t.allclose(base,total[l][0,0],rtol=1e-8,atol=1e-25)
            seed=1400627+l*47+i
            alternatives=[]
            for p in range(8):
                v=t.rand((16,len(C)),device=D,generator=gen(seed+p*3))
                idx=v.argsort()
                sign=(2*t.randint(0,2,v.shape,device=D,generator=gen(seed+p*3+1))-1).double()
                cov=C[idx[:,:,None],idx[:,None,:]]*sign[:,None]*sign[:,:,None]
                proj=((W@cov)*W).sum(-1)
                alternatives.append(t.stack([rho(L[z::2],proj[:,z::2]) for z in (0,1)]).mean(0))
            val=t.cat(alternatives)
            rotation[l].append(val)
            emit("ROTATE",[l,i,quant(val),(val>=item[0,0]).sum(),C.trace().square()/C.square().sum()])
    return {l:dict(call(t.stack(plan[-1])),rotated=quant(t.stack(rotation[l]).quantile(.5,dim=0))) for l,plan in plans.items()},{}

