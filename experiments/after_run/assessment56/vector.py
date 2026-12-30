"""List operations. Demonstration screen, discovery ranking, held intervention."""
from tokens import *
from lastpos import Cache
v={s:i for i,s in enumerate(src('vocab'))}
words=[s.strip() for s in v if s.startswith(' ') and s[1:].isalpha() and s[1:].isascii() and s.islower() and len(s)>3 and s.title() in v]
g=t.Generator(device=gpu).manual_seed(614)
pool=[words[j] for j in t.randperm(len(words),generator=g,device=gpu)[:1152].tolist()]
rows=list(zip(pool[::3],pool[1::3],pool[2::3]))
def fmt(r):return 'Input: '+', '.join(r)+'\nOutput:'
def correct(r,j):return ' '+(r[2*(j%2)].title() if j>=2 else r[2*(j%2)])
def examples(j):
    prompts=[]
    for shift in [0,1]:
        for i,r in enumerate(rows[144:192]):
            demo=rows[i%24*6:i%24*6+6]
            prompts.append(''.join(fmt(a)+correct(demo[(k+shift)%6],j)+'\n' for k,a in enumerate(demo))+fmt(r))
    return encode(prompts)
tasks=[examples(j) for j in range(4)]
Q=encode([fmt(r) for r in rows[192:]])
answers=I([[v[correct(r,j)] for r in rows[144:]] for j in range(4)])
def measure(k,w):
    L=Cache(w,*Q)
    writes=[];results=[]
    for j,(x,n) in enumerate(tasks):
        donor=Cache(w,x,n);cap={}
        y=donor.live(save=cap)[0]
        demo=(logits(w,y).argmax(1).view(2,48)==answers[j,:48]).float()
        # Two queries per demo set.
        adv=ci((demo[0]-demo[1]).view(2,24).mean(0),3.25)
        values=[]
        for i in range(16):
            val=cap[i][0][0].view(2,48,12,32).mean(1)
            values.append(t.einsum('qhr,dhr->qhd',val,W(w,i,'attn_out').view(384,12,32)))
        writes.append(t.cat(values,1))
        results.append(dict(demo=demo.sum(1),adv=adv))
    gen=t.Generator(device=gpu).manual_seed(5001)
    for j,H in enumerate(writes):
        labels=answers[j,48:]
        clean=(logits(w,L.h).argmax(1)==labels).float()
        options=[]
        for i in [2,5,8,11,14]:
            x=L.history[i+1][0].detach().requires_grad_()
            p=L.live(i+1,x0=x)[0]
            f=logprob(w,p[:32],labels[:32]).sum()
            g=t.autograd.grad(f,x)[0][:32].mean(0)
            vecs=[];idx=[]
            for kind,R in enumerate([H[0],H[0]-H[1]]):
                order=(R@g).argsort(descending=True)
                for n in [5,20,60]:
                    for factor in [1,3]:
                        vecs.append(R[order[:n]].sum(0)*factor)
                        idx.append((kind,order[:n],factor))
            def inject(vecs):
                h=L.live(i+1,width=len(vecs),x0=(L.history[i+1][0]+t.stack(vecs)[:,None]).flatten(0,1))
                z=logits(w,h)
                return (z.argmax(-1)==labels).float(),z.log_softmax(-1).gather(-1,labels[None,:,None].expand(len(z),-1,1)).squeeze(2)
            a,b=inject(vecs)
            s=(a[:,:32].sum(1)*1000+b[:,:32].mean(1))
            m=int(s.argmax())
            kind,order,factor=idx[m];vec=vecs[m]
            null=H[1,order].sum(0)*factor
            other=writes[j^1]
            wrong=(other[0]-(other[1] if kind else 0))[order].sum(0)*factor
            rand=unit(t.randn(384,device=gpu,generator=gen))*vec.norm()
            ctr=inject([null,wrong,rand])[0]
            options.append((s[m],i,kind,len(order),factor,t.cat([a[m:m+1],clean[None],ctr])[:,32:]))
        q=int(t.stack([item[0] for item in options]).argmax())
        _,i,kind,width,factor,test=options[q]
        results[j].update(layer=i,kind=kind,width=width,factor=factor,n=test.size(1),hits=test.sum(1),gain=ci((test[0]-test[1:]).T,3.25))
    return dict(results=results)
run(measure)
