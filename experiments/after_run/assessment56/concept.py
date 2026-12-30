from tokens import *
from lastpos import Cache
items=src('items')
vocab={v:j for j,v in enumerate(src("vocab"))}
fixed={}
panels=[]
for r in range(2):
    ns=items['nouns'][:80]+items['nouns'][80+70*r:150+70*r]
    x,n=encode([items['frames'][12+2*r+f].format(w+'s'*a) for f in range(2) for w in ns for a in range(2)])
    tar=I([vocab[s] for s in ([' is',' are'] if r==0 else [' was',' were'])])
    panels.append((x,n,tar,len(ns)))
def examine(k,w,r):
    g=t.Generator(device=gpu).manual_seed(571+r)
    x,n,tar,N=panels[r]
    b=A(len(n));test=b[b//2%N>=80];train=b[b//2%N<80]
    sign=(b%2*2-1).float()
    def join(a):return a[test].reshape(2,N-80,2,*a.shape[1:]).double().mean((0,2))
    L=Cache(w,x,n);y=L.h
    clean=logits(w,y)[:,tar]
    diff=clean[:,1]-clean[:,0]
    res={'clean':ci(join(sign*diff)), 'accuracy':ci(join((sign*diff>0).float()))}
    for i in [3,7,11]:
        z=L.history[i+1][0]
        # Independent examples. Gradient through live suffix, only last position.
        v=F.normalize(((z[train]*sign[train,None]).mean(0)),dim=0)
        if k==29052:fixed[r,i]=v
        p=sign[train][t.rand(16,len(train),generator=g,device=gpu).argsort(1)]
        shuffle=unit(p@z[train])
        rand=unit(t.randn(16,384,generator=g,device=gpu))
        vec=t.cat([v[None],fixed[r,i][None],shuffle,rand])
        # Differentiate the original graph with every other input position fixed.
        inputs=w['wte.weight'][x]
        old=layers(w,inputs,0,i+1).detach().requires_grad_()
        assert (old[b,n-1]-z).abs().max()<.0002
        scores0=logits(w,layers(w,old,i+1)[b,n-1])
        grad=t.autograd.grad(F.cross_entropy(scores0,tar[b%2],reduction='sum'),old)[0][b,n-1]
        G=(grad[test]@vec.T).square().sum(0).clamp_min(1e-24).log2()
        gain=G[:2,None]-t.stack([G[2:18].mean(),G[18:].mean()])
        feat=(z-z[train].mean(0))@vec[:2].T
        acc=ci(join((feat*sign[:,None]>0).float()))
        # Swap coordinates without moving the other 383 dimensions, and equal-size random.
        delt=feat[b^1]-feat
        changes=t.cat([delt.T[:,:,None]*vec[:2,None,:],delt.T[:,:,None]*unit(t.randn(2,len(n),384,generator=g,device=gpu))])
        pp=old.detach().repeat(4,1,1)
        pp[A(len(pp)),n.repeat(4)-1]+=changes.flatten(0,1)
        post=logits(w,layers(w,pp,i+1)[A(len(pp)),n.repeat(4)-1])[:,tar].view(4,len(n),2)
        cost=((diff[None,:]-(post[:,:,1]-post[:,:,0]))*sign).T
        res[i]=dict(over=gain,acc=acc,damage=ci(join(cost)),excess=ci(join(cost[:,:2]-cost[:,2:])),alignment=v@fixed[r,i],rows=join((feat*sign[:,None]>0).float()))
    return res
def migration(k,w):
    x,n,tar,N=panels[0]
    b=A(len(n));tr=b[b//2%N<80];test=b[b//2%N>=80]
    L=Cache(w,x,n)
    idx=b%2;sg=(idx*2-1).float()
    def group(a):return a[test].reshape(2,N-80,2,-1).mean((0,2))
    d=(w['ff_out.weight'][tar[1]]-w['ff_out.weight'][tar[0]])*w['ln_f.weight']
    clean=(oracle.rms(L.h)@d)*sg
    rows=[]
    for i in range(16):
        x=L.history[i+1][0] if i<15 else L.h
        center=x[tr].mean(0)
        direction=unit((x[tr]*sg[tr,None]).mean(0))
        if k==29052:fixed['layer',i]=direction
        y=(x-center)@direction
        v=(x-center)@fixed['layer',i]
        Q=direction.roll(59)
        shifted=x[None]-y[:,None]*t.stack([direction,Q])[:,None]
        if i==15:after=shifted.flatten(0,1)
        else:
            # Final position cached replay starts directly after the chosen layer.
            src=L.history[i+1]
            alt=Cache.__new__(Cache);alt.__dict__.update(L.__dict__);alt.history=L.history.copy()
            alt.history[i+1]=(x-y[:,None]*direction,*src[1:])
            actual=alt.run(start=i+1)[0]
            alt.history[i+1]=(x-y[:,None]*Q,*src[1:])
            after=t.cat([actual,alt.run(start=i+1)[0]])
        damage=clean-(oracle.rms(after)@d).reshape(2,-1)*sg
        rows.append(ci(group(t.stack([(y*sg>0).float(),(v*sg>0).float(),damage[0],damage[0]-damage[1]],1)),3.4))
    return t.stack(rows)
def one(k,w):
    return dict(main=examine(k,w,0),reserve=examine(k,w,1),depth=migration(k,w))
run(one,dates=list(reversed(M['model_dates'])))
