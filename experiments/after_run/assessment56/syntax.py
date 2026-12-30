from tokens import *
fin=src('fin');vocab={w:j for j,w in enumerate(src('vocab'))}
words=fin[1]
def grammar(fmt):
    return encode([fmt.format(w+'s'*s)+' '+('is' if s==u else 'are')+' here.' for w in words for s in range(2) for u in range(2)])
gram=[grammar(f) for f in ["The {} in the picture","The {} in the background"]]
irreg=list(dict.fromkeys(tuple(s.split('/')) for s in Path('in_grammar').read_text().split('"""')[1].split()))
pairs=[[(w,w+'s') for w in words],irreg]
pp=[encode([fmt.format(w) for pair in p for w in pair]) for p in pairs for fmt in ["Recently the {}","Apparently the {} by the window"]]
def syntax(w):
    out=[]
    for x,n in pp:
        h=w['wte.weight'][x];r={}
        for i in range(16):
            h,z,*_=oracle.block(w,i,h,record=True)
            for b,j in [(13,727),(14,1373),(15,1507)]:
                if i==b and mask[i,j]:
                    d=z[A(len(n)),n-1,j].view(-1,2)
                    r[i]=ci(d[:,0]-d[:,1],3)
        out.append(r)
    return out
def nsi(x):
    a,b=x.double().view(-1,2,x.size(-1)).unbind(1)
    m=len(a)
    perm=t.rand(500,m,device=gpu,generator=t.Generator(device=gpu).manual_seed(412)).argsort(1)<m//2
    H=t.cat([t.ones_like(perm[:1]),perm]).double()
    total=lambda a,b:H@(a-b)+b.sum(0)
    U=total(a,b);V=(a+b).sum(0)-U
    Q=total(a*a,b*b);P=(a*a+b*b).sum(0)-Q
    S=(1-((a*b).sum(0)-U*V/m)/((Q-U*U/m)*(P-V*V/m)).clamp_min(1e-25).sqrt())/2
    return (S[0]-S[1:].mean(0))/S[1:].std(0).clamp_min(1e-10)
def channels(w):
    out=[]
    for x,n in gram:
        h=layers(w,w['wte.weight'][x],0,6)
        r=A(len(n))
        def gap(z):
            y=layers(w,z,6)
            ix=n[:,None]-4+A(3)
            lp=logprob(w,y[r[:,None],ix],x[r[:,None],ix+1])
            q=lp.sum(1).view(-1,2,2)
            return q[:,:,0]-q[:,:,1]
        base=gap(h)
        select=nsi(h[r,n-1])
        mag=h.square().mean((0,1))
        pair=I([154,257,213,48])
        alt=(mag[:,None]-mag[pair]).abs().masked_fill(t.isin(A(384),pair)[:,None],t.inf).argsort(0)[:10]
        allj=t.cat([pair,alt.flatten()])
        damage=[]
        for j in allj:
            z=h.clone();z[:,:,j]=0
            damage.append((base-gap(z)).mean(1))
        v=t.stack(damage,1);d=v[:,:4];ctrl=v[:,4:].view(len(words),10,4).mean(1)
        out.append(dict(n=len(words),gap=ci(base,3),nsi=select[pair],damage=ci(d,3),difference=ci(d[:,1::2]-d[:,::2],3),excess=ci(d-ctrl,3)))
    return out
def one(k,w):return dict(number=syntax(w),channels=channels(w))
run(one)
