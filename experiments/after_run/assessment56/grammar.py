from lib import *
ids={v:j for j,v in enumerate(src('vocab'))}
def w1(s):return ids[' '+s]
nouns=[w for w in src('nouns') if w not in ('wall','gate') and ' '+w in ids and ' '+w+'s' in ids]
g=t.Generator(device=gpu).manual_seed(412)
sel=t.randperm(len(nouns),device=gpu,generator=g)[:176]
assert len(sel)==176
noun=I([[w1(w),w1(w+'s')] for w in nouns])[sel]
X=I([[[[ids['The'],0,w1(p),w1('the'),w1(d)] for _ in range(2)] for d in ['wall','walls']] for p in ('beyond','below','opposite','alongside')])
X=t.cat([X[None,:2].repeat(48,1,1,1,1),X[None,2:].repeat(128,1,1,1,1)])
X[:,:,:,:,1]=noun[:,None,None,:];X=X.reshape(-1,5)
n=48*8
sg=T([1.,-1.]).repeat(len(X)//2)
def group(x):return x.view(128,8,*x.shape[1:]).double().mean(1)
def roll(w,v,y,dir):
    for i in range(16):y=ffn(w,i,y+F.linear(v[...,i,:],W(w,i,'attn_out')))
    return (oracle.rms(y)*dir).sum(-1)
def capture(w):
    y=w['wte.weight'][X]
    V=[];Z=[];num={}
    for i in range(16):
        V.append(heads(w,i,y).flatten(1))
        y,p,*_=oracle.block(w,i,y,record=True)
        Z.append(oracle.rms(y[:,-1]))
        for j,u in [(14,1373),(15,1507)]:
            if j==i and mask[i,u]:
                a=p[n:,-1,u].view(128,4,2)
                b=p[n:,1,u].view(128,4,2)
                num[i]=ci(t.stack([(z[:,:,1]-z[:,:,0]).mean(1) for z in (a,b)],1),3)
    return t.stack(V,1),t.stack(Z,1),num
def direction(w):return w['ln_f.weight']*(w['ff_out.weight'][w1('is')]-w['ff_out.weight'][w1('are')])
def center(z):return F.normalize((z[:n]*sg[:n,None,None]).mean(0),dim=-1)
def accuracy(x):return ci(group((x>0).float()),2)
def measure(k,w):
    global fixed,fin
    v,z,num=capture(w)
    start=w['wte.weight'][X[:,-1]]
    d=direction(w)
    if k==29052:fixed=center(z);fin=d
    agree(roll(w,v,start,d),(z[:,-1]*d).sum(-1),.00024)
    va=v[:n].detach().clone().requires_grad_(True)
    grad=t.autograd.grad((roll(w,va,start[:n],d)*sg[:n]).sum(),va)[0]
    order=((va.detach()-va.detach()[A(n)^1])*grad).view(n,192,32).sum(2).mean(0).argsort(descending=True)
    fit=center(z)
    g=t.Generator(device=gpu).manual_seed(291)
    shuffle=F.normalize((z[:n]*sg[t.randperm(n,device=gpu,generator=g),None,None]).mean(0),dim=-1)
    V=v[n:].reshape(-1,192,32);s=sg[n:];other=A(len(V))^1
    clean=(z[n:,-1]*d).sum(-1)*s
    full=-clean[other]
    denom=group((clean-full).abs())
    zt=z[n:]
    probes={}
    for name,vv in [('refit',fit),('frozen',fixed),('shuffle',shuffle),('native',d),('final',fin)]:
        val=(zt*vv).sum(-1)
        probes[name]=accuracy(val*s[:,None])
        probes[name+'_center']=accuracy((val-(z[:n]*vv).sum(-1).mean(0))*s[:,None])
    sizes=I([1,2,3,4,8,12,16,24,32,48,64,96,128,160,192])
    masks=[order.argsort()[None,:]<sizes[:,None],order.flip(0).argsort()[None,:]<sizes[:,None]]
    q=I([151,186,178,163])
    # 14 * 12 + 10 = 178, 13 * 12 + 7 = 163
    pairs=(A(192)[None,None,:]==q.view(2,2,1)).any(1)
    masks.extend([pairs,~pairs,pairs.roll(1,1),A(192)[None,:]==A(192)[:,None]])
    allmask=t.cat(masks)
    edits=[]
    for m in allmask.split(24):
        changed=t.where(m[:,None,:,None],V[other],V)
        edits.append(roll(w,changed.view(len(m),len(V),16,384),start[n:].expand(len(m),-1,-1),d)*s)
    y=t.cat(edits)
    assert (y[len(sizes)-1]-full).abs().max()<.0003
    diff=ci(group(t.stack([(clean-y[-192+j]) for j in (151,186,178,163)],1)),3)
    def cells(z):return ci(z.view(128,2,2,2).mean(1),3)
    err=(y[:2*len(sizes)]-full).abs()
    rel=err.sum(1)/(clean-full).abs().sum().clamp_min(1e-15)
    e=err.view(len(err),128,8).mean(2).T
    # Paired excess over the 20% boundary, for all prefix sizes.
    bounds=ci(e-.2*denom[:,None],3.5)
    costs=(clean-y[-192:]).view(192,128,8).mean(2).T
    acc=(clean>0).view(128,8).float().mean(1)
    return dict(gap=cells(clean),accuracy=ci(acc),margin=ci(clean.view(128,4,2).mean(1)),num=num,readers=probes,
                accuracy_rows=acc,order=order[:10],swaps=t.stack([cells(v) for v in y[2*len(sizes):][:6]]),cost=diff,
                # paired lemma rows for simultaneous tests of reciprocal changes
                carriers=costs[:,q],all_cost=costs.mean(0),max_discrepancy=(y[len(sizes)-1]-full).abs().max(),
                sizes=sizes,error=rel,bounds=bounds,den=ci(denom))
if __name__=='__main__':run(measure,dates=list(reversed(M['model_dates'])))
