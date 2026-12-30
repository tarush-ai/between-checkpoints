from lab29 import *
N=385
def code():
    return at(23000,291100)[:2*N].view(N,2)+24001
def cycle(j):
    p=at(N,291120+j)
    # Edge-disjoint regular graphs via distinct circular offsets on a common permutation.
    p=at(N,291120)
    return t.stack([p,p.roll(-1-3*j),p.roll(-2-6*j)],1)
def inputs(group,length,seed):
    k=group.size(1);n=len(group)
    sign=(ar(2**k)[:,None]>>ar(k))&1
    choices=code()[group]
    values=choices[:,None].expand(-1,len(sign),-1,-1).gather(3,sign[None,:,:,None].expand(n,-1,-1,-1)).squeeze(-1)
    q=t.rand(n,20000,device=D,generator=gen(seed)).topk(length+2*k,1).indices+10
    K=q[:,None,:length].expand(-1,len(sign),-1)
    parts=[t.full_like(K[:,:,:1],50279)]
    for i in range(k):
        parts.extend([K,values[:,:,i:i+1],q[:,None,length+2*i:length+2*i+2].expand(-1,len(sign),2)])
    return t.cat(parts+[K],-1),1-2*sign
def view(w,group,length,seed):
    x,s=inputs(group,length,seed)
    z=t.cat([End(w,j).end for j in x.flatten(0,1).split(192)])
    return z.view(len(x),len(s),384).double(),s.double()
def axes(w):
    O=w['ff_out.weight'].double()
    g=w['ln_f.weight'].double()
    return (O[code()[:,0]]-O[code()[:,1]])*g
def margins(w,x,ids):
    return t.einsum('nbd,nkd->nbk',x/(x.square().mean(2,True)+1.e-6).sqrt(),axes(w)[ids])
def learn(w):
    # All operators have a single input vector with no pair or sign-dependent anchor.
    ids=ar(N)[:,None]
    z=t.stack([view(w,ids,10,291201+j)[0] for j in range(5)])
    return z
def forecast(w,z,edges):
    # Assign overlap, amplitude, full response and signed cross loss scores from singles.
    a,b=edges[:,:2].T
    D=((z[:,:,0]-z[:,:,1])/2).mean(0)
    O=w['ff_out.weight'].double();gain=w['ln_f.weight'].double()
    x=z.mean(0)
    inv=(x.square().mean(2,True)+1e-6).rsqrt()
    p=(x*gain*inv@O.T).softmax(-1)
    grad=(p@O-O[code()])*gain
    G=inv*(grad-x*(grad*x).mean(2,True)*inv.square())
    unit=lambda z:nn.normalize(z,dim=-1)
    # Negative alignment of loss gradients and signed interference across matching assignments.
    anti=-(unit(G[a])*unit(G[b])).sum(-1).mean(1)
    O0=axes(w)
    risk=t.stack([(G[a]*D[b,None]).sum(2),(G[b]*D[a,None]).sum(2)],2)
    cross=risk.abs().mean((1,2))
    score=cross*(1+.5*anti)
    geom=(unit(O0[a])*unit(O0[b])).sum(1).abs()
    strength=-(D[a].norm(dim=1)+D[b].norm(dim=1))
    overlap=(unit(D[a])*unit(D[b])).sum(1).abs()
    risk0=t.stack([risk[:,0,0],risk[:,1,0]],1)
    # B sign positive is its first value. Predict direction of change in A loss for A positive.
    return dict(rank=t.stack([score,score*0,strength,geom,overlap,score.roll(19)]),signed=risk0[:,0],victim=risk.abs().mean(1).argmax(1),
        top=score.argmax(),repair='restore signed native contrast of predicted victim, equal norm to competing directions')
def run(item):
    w=physical(29052)
    z=learn(w)
    edges=t.stack([cycle(j) for j in (1,2)])
    assert t.unique(edges[:,:,:2].sort(2).values.flatten(0,1),dim=0).size(0)==2*N
    return dict(n=N,dimension=384,assignments='all four and all eight',predictions=[forecast(w,z,a) for a in edges],
        graph=edges,code_sha=h.sha(code().cpu().numpy().tobytes()),rank=t.linalg.matrix_rank((z[:,:,0]-z[:,:,1]).mean(0)))
