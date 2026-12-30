from tokens import *
from lastpos import Cache
C=Path('in_facts').read_text().split('"""')[1].strip().splitlines()
chains=[s.split("/") for s in C]
vocab={w:j for j,w in enumerate(src('vocab'))}
world=[(r['city'],r['country']) for r in src('cities') if r['city'] and r['country'] and r['city']!=r['country'] and ' '+r['country'] in vocab]
us=[z[:2] for z in chains]
formats=["I traveled to {},","The city of {},","Our offices are in {},","A flight to {},","The weather in {},","We arrived in {},"]
xy=us+world
D=prepared([(fmt.format(c),[b]) for fmt in formats for c,b in xy])
eligible=T([' '+b in vocab and b not in c for c,b in xy]).bool()
hop=prepared([(fmt.format(row[i]),[row[2]]) for i,fs in [(1,["The state capital of {} is","The capital of the state of {} is","US state capitals: {} -","State: {}. Capital:"]),(0,["The capital of the state containing {} is","{} is in a state whose capital is","US state capitals: the state where {} is located -","City: {}. State capital:"])] for fmt in fs for row in chains])
def facts(w,k):
    global ids0,sel,ctrl
    _,ok,_=scores(w,D)
    ok=ok.view(6,-1)
    robust=ok[:2].all(0)&eligible
    _,a,_=scores(w,hop)
    links=a.view(2,4,-1).any(1)
    z=dict(n=len(xy),qualified=robust.sum(),first=ok[:2,:len(us)].any(0).sum(),second=links[0].sum(),
           both=(ok[:2,:len(us)].any(0)&links[0]).sum(),direct=links[1].sum(),chains=len(us))
    if k==29052:ids0=robust.nonzero().flatten()
    if len(ids0)<12:return z
    J=ids0;K=len(J);idx=A(K)
    x,line,_,n,targets,*_=D
    def cache(f):
        u=J+len(xy)*f
        return Cache(w,x[u],n[u])
    target=targets[J,0]
    if k==29052:
        aa=[]
        for f in (0,1):
            L=cache(f);L.check()
            scores0=[]
            for scale in A(8).add(1)/8:
                h,p=L.run(edit=lambda i,v:v*scale,grad=True)
                lp=logits(w,h).log_softmax(-1)[idx,target]
                scores0.append(t.stack(t.autograd.grad(lp.sum(),p),1)/scale)
            aa.append((t.stack(scores0).mean(0)*L.z).flatten(1))
            if not f:ref=L.z.abs().mean(0)
        best=t.minimum(*aa);absmax=t.maximum(*[a.abs() for a in aa])
        high,ix=absmax.topk(2,dim=0)
        rank=best-1.5*t.where(ix[0]==idx[:,None],high[1],high[0])
        sel=rank.masked_fill(~mask.flatten(),-t.inf).topk(3).indices
        selected=t.zeros_like(rank,dtype=t.bool).scatter_(1,sel,True)
        controls=[]
        for l in range(3):
            layer=sel[:,l]//1536
            mag=ref.flatten()[sel[:,l]]
            loss=(ref[layer]-mag[:,None]).abs()
            avoid=selected.view(K,16,1536)[idx,layer]|~mask[layer]
            pick=loss.masked_fill(avoid,t.inf).argmin(1)+1536*layer
            controls.append(pick)
            selected[idx,pick]=True
        ctrl=t.stack(controls,1)
        z['chosen']=sel
    vals=[]
    choices=t.cat([sel,ctrl]+[sel.roll(j,0) for j in [1,5,9,13,17,21,25,29]])
    for f in range(2,6):
        L=cache(f)
        l=logits(w,L.h).log_softmax(-1)[idx,target]
        ix=idx.repeat(10)
        damage=l-logits(w,L.knock(ix,choices)).log_softmax(-1)[A(len(ix)),target[ix]].view(10,K)
        vals.append(t.stack([damage[0],damage[1],damage[2:].mean(0),damage[0]-damage[1],damage[0]-damage[2:].mean(0)],1))
    z.update(frozen_n=K,common=robust[J].sum(),clean=ci(ok[2:,J].float().mean(0)),cost=ci(t.stack(vals).mean(0),3))
    return z
AB=I([vocab[' A'],vocab[' B']])
Q=src('questions')
def query(j,par):
    a,b,c=Q[j];txt=['The capital of ','Capital city of '][par]+a
    return [f"{u} : A\n{v} : B\n{txt} is {b}.\n{b} :" for u,v in [(b,c),(c,b)]]
pan=[encode([s for j in range(len(Q)) for s in query(j,p)]) for p in range(2)]
sign=T([1.,-1.]).repeat(len(Q))
def choices(w,k):
    global train,test,units,null,anchor,sets
    MW=(w['ff_out.weight'][AB[0]]-w['ff_out.weight'][AB[1]])*w['ln_f.weight']
    def score(h,ix):return (oracle.rms(h)*MW).sum(1)*sign[ix]
    L=Cache(w,*pan[0]);base=score(L.h,L.ix).view(-1,2)
    good=(base>0).all(1);q=A(len(Q));choice=q[good&(q%2==0)&(q<len(Q)-1)]
    result=dict(n=len(Q),both=good.sum(),independent=len(choice),anchor40=base[40])
    index=lambda v:(v[:,None]*2+A(2)).flatten()
    if k==29052:
        train=choice[choice<72];test=choice[choice>=72]
    if min(len(train),len(test))<10:return result
    if k==29052:
        L.check();g=t.Generator(device=gpu).manual_seed(678)
        def est(ix):
            h,p=L.run(ix,grad=True)
            return (t.stack(t.autograd.grad(score(h,ix).sum(),p),1)*L.z[ix]).flatten(1)
        itr=index(train)
        r=L.z[itr].flatten(1)
        stable=(r.mean(0).abs()/r.std(0).clamp_min(1e-5)>3)&mask.flatten()
        if stable.sum()<12:raise RuntimeError("insufficient stable units")
        units=est(itr).view(-1,2,24576).mean(0).amin(0).masked_fill(~stable,-t.inf).topk(12).indices
        def controls(u):
            order=t.rand(mask.shape,device=gpu,generator=g).masked_fill(~mask,t.inf)
            order.flatten()[u]=t.inf
            a=u//1536
            j=(a[:,None]==a[None,:]).tril(-1).sum(1)
            return order.argsort(1)[a,j]+1536*a
        null=controls(units)
        anchor=train[base[train].amin(1).argmin()].view(1)
        v=est(index(anchor))[base[anchor].argmin()]
        pool=v.masked_fill(~mask.flatten()|(A(len(v))<12*1536),-t.inf).topk(12).indices
        sets=(pool,controls(pool))
        result.update(units=units,anchor=anchor,sets=sets)
    itr=index(train);ite=index(test)
    for p in (0,1):
        if p:L=Cache(w,*pan[p])
        ref=L.z[itr].flatten(1)[:,units];a=L.z[ite].flatten(1)[:,units]
        dist=t.cdist(a.abs(),ref.abs())
        same=ite[:,None]%2==itr[None,:]%2
        donors=t.cat([t.zeros_like(a),t.zeros_like(a),ref.mean(0).expand_as(a),ref[dist.masked_fill(~same,t.inf).argmin(1)],ref[dist.masked_fill(same,t.inf).argmin(1)]])
        indexes=ite.repeat(5)
        picks=t.cat([v[None].expand(len(ite),-1) for v in (units,null,units,units,units)])
        clean=score(L.h[ite],ite)
        cost=clean-score(L.knock(indexes,picks,donors),indexes).view(5,-1)
        # Equivalence by paired donor cost plus/minus ten percent of clean.
        y=t.stack([clean,*cost,cost[0]-cost[1],*(cost[2:]-.1*clean),*(cost[2:]+.1*clean)],1)
        result[str(p)]=dict(cells=ci(y.view(-1,2,13),2.1),combined=ci(y.view(-1,2,13).mean(1),2.1),n=len(test),both=(clean.view(-1,2)>0).all(1).sum())
        if not p and good[anchor] and k in src('grid')['8']:
            bits=(A(4096)[:,None]>>A(12))%2==1
            result['flips']=[]
            for pool in sets:
                ix=index(anchor).repeat(4096)
                y=score(L.knock(ix,pool,bits=bits.repeat_interleave(2,0),start=12),ix).view(4096,2)
                flip=y<-.0001
                sub=flip.clone()
                for j in range(12):
                    sub|=sub[A(4096)&~(1<<j)]
                smaller=t.stack([sub[A(4096)&~(1<<j)]&bits[:,j,None] for j in range(12)]).any(0)
                mini=flip&~smaller
                result['flips'].append(dict(n=flip.sum(0),minimal=mini.sum(0),disjoint=(mini&sub[4095-A(4096)]).any(0),single=flip[bits.sum(1)==1].sum(0)))
    return result
run(lambda k,w:dict(facts=facts(w,k),choices=choices(w,k)),dates=list(reversed(M['model_dates'])))
