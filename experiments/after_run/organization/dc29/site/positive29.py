from port29 import *
def run(item):
    # Known sparse code with disjoint random receiver backgrounds.
    W=t.eye(385,device=D,dtype=F)
    Q=t.linalg.qr(W[:,:384]-1/385).Q
    simplex=nn.normalize(Q,dim=1)
    labels=(at(N,299075)%2)*2-1
    A=labels[:,None]*simplex
    cases=[]
    for g in (1,2):
        ix=cycle(g)[:,:2]
        bits=T([[1,1],[1,-1],[-1,1],[-1,-1]])
        for k in ("orthogonal","simplex","alias","offset","project16"):
            E=ix
            V=A
            if k=='orthogonal':
                V=labels[:384,None]*W[:384,:384]
                E=ix[(ix!=384).all(1)]
            if k=='project16':
                V=nn.normalize(A@t.linalg.qr(t.randn((384,16),device=D,dtype=F,generator=gen(299076))).Q,dim=1)
            if k=='alias':
                V=A.clone()
                V[ix[::3,1]]=A[ix[::3,0]]
            if k=='offset':V=A[:1].expand_as(A)
            # Frozen read matrix and toggles. Predict collisions using only cross-coupling.
            B=V[E];c=(B[:,0]*B[:,1]).sum(1).abs()
            predict=(2*c>.01)|(1-c<=.02)
            bg=t.randn((len(B),1,V.size(1)),dtype=F,device=D,generator=gen(299080+g))*.0001
            x=bits@B+bg
            base=x@B.mT
            valid=(base*bits>.02).all((1,2))
            passes=[];corrected=[]
            for i in [0,1]:
                z=x-2*bits[:,i,None]*B[:,i,None]
                score=z@B.mT
                passes.append(((score[:,:,i]*bits[:,i]<-.02)&((score[:,:,1-i]-base[:,:,1-i]).abs()<=.01)).all(1))
                # Explicit mixture-aware inverse on eligible two-dimensional pairs only.
                dual=(t.linalg.pinv(B)).mT
                y=x-2*bits[:,i,None]*dual[:,i,None]
                corrected.append((((y@B.mT-base)*.5+bits[:,i,None]*t.eye(2,device=D,dtype=F)[i]).abs()<=.005).all((1,2)))
            use=valid&t.stack(passes).all(0)
            cases.append(dict(k=k,g=g,n=len(E),rank=t.linalg.matrix_rank(V),signs=valid.sum(),passes=use.sum(),
                         wrong=(predict==use).sum(),inverse=t.stack(corrected).all(0).sum(),
                         permuted=((x@V[at(len(V),299090)[E]].mT*bits>.02).all((1,2))).sum()))
    # Sparse independent vs clustered draws. Simulated boundary behavior of the 6-SE band.
    sim=[]
    for p in [.001,.01,.1,.5]:
        for blocks in [1,8]:
            z=(t.rand(4096,256//blocks,device=D,generator=gen(299100+blocks))<p).double()
            b=bracket(z.repeat_interleave(blocks,1).T)
            sim.append(dict(rate=p,cluster=blocks,n=len(z),miss=((b[:,1]>p)|(b[:,2]<p)).sum(),empty=(z.sum(1)==0).sum()))
    return dict(rows=cases,sim=sim)
