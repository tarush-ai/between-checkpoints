from action26 import *
def rms(x):return x.square().mean().sqrt().clamp_min(1e-7)
def encode(a,x,k=32):
    ctr,s,E,b,W,d=a
    v=(x-ctr)/s
    p=(v-d)@E+b
    vals,idx=p.topk(k,-1)
    u=t.zeros_like(p).scatter_(-1,idx,vals.relu())
    return u,(u@W+d)*s+ctr
def fit(x,val,old=None,epochs=12):
    # Three independent dictionaries with batched optimizer state. Reset moments at date changes.
    start=tick()
    if old is None:
        ctr=x.mean(0);scale=rms(x-ctr)
        W=nn.normalize(t.stack([t.randn((1536,384),generator=gen(seed),device=D) for seed in (261,262,263)]),dim=-1)
        E=W.mT.contiguous()
        b=x.new_zeros((3,1,1536));d=x.new_zeros((3,1,384))
    else:
        ctr,scale,E,b,W,d=[p.clone() for p in old]
    params=[E,b,W,d]
    x=(x-ctr)/scale
    m=[t.zeros_like(v) for v in params];v2=[t.zeros_like(v) for v in params]
    curves=[];tm=[];best=None;first=None;step=0
    for epoch in range(epochs):
        hits=b[:,0]*0
        err=[]
        for batch in x[at(len(x),26262+epoch)].split(4096):
            step+=1
            pre=batch-d
            proj=pre@E+b
            top,idx=proj.topk(32,-1)
            u=t.zeros_like(proj).scatter_(-1,idx,top.relu())
            hits+=(u>0).sum(1)
            e=(u@W-pre)
            err.append(e.square().mean((1,2)))
            e=e/len(batch)
            g=(e@W.mT)*(u>0)
            grad=[pre.mT@g,g.sum(1,True),u.mT@e,e.sum(1,True)-g.sum(1,True)@E.mT]
            for a,r,j,k in zip(params,grad,m,v2):
                j.lerp_(r,.1);k.mul_(.999).addcmul_(r,r,value=.001)
                a.addcdiv_(j,k.sqrt().add_(1e-8),value=-.002*(1-.999**step)**.5/(1-.9**step))
            W.div_(W.norm(dim=-1,keepdim=True).clamp_min_(1e-9))
        this=(ctr,scale,E,b,W,d)
        code,recon=encode(this,val)
        loss=(recon-val).square().mean((1,2))/(val-ctr).square().mean()
        curves.append(t.stack([t.stack(err).mean(0),loss,(hits==0).float().mean(1),(code>0).float().sum(-1).mean(1)],-1))
        if first is None:
            first=tuple(p.clone() for p in this)
            best=first;minimum=loss
        else:
            best=(ctr,scale,*[t.where((loss<minimum)[:,None,None],p,q) for p,q in zip(this[2:],best[2:])])
            minimum=t.minimum(loss,minimum)
        tm.append(tick()-start)
        if epoch>=4 and ((t.stack(curves[-3:])[:,:,1].diff(dim=0).abs()/t.stack(curves[-3:-1])[:,:,1])<.02).all():break
    return best,first,t.stack(curves),tm
def extract(w,bank):
    corpus=bank['corpus'].long()&65535
    out=[]
    for batch in corpus.split(512):
        z,m=passnet(w,batch,None,False)
        out.append(t.stack([z,*[m[l][0]+m[l][3] for l in hooks]]).flatten(1,2))
        del z,m
    a,b,d=t.cat(out,1).unbind(0)
    assert a.shape==(131072,384)
    return a,{5:b,11:d}
def jt(c,l):
    v=hidden(c,l)
    basis=t.linalg.qr(t.randn((384,16),device=D,generator=gen(26993))).Q.T
    with t.enable_grad():
        q=v.expand(16,-1,-1).clone().requires_grad_(True)
        z=c.suffix(l,q)
        u,=t.autograd.grad(z,q,basis[:,None].expand_as(z))
    a,b=v.mean(0),c.clean.mean(0)
    factor=rms(c.clean-b)/rms(v-a)
    A=factor*t.eye(384,device=D)
    return a,b,A+(u.mean(1)-basis@A).T@basis
def corpus_context(w,bank):
    a=(bank['corpus'][:128].long()&65535)
    b=t.rand((128,48000),generator=gen(26992),device=D).topk(32,1).indices+32
    b[:,0]=50279;b[:,-8:]=b[:,1:9]
    return [End(w,x) for z in (a,b) for x in z.split(64)]
def affine(x,z):
    a=x.mean(0);b=z.mean(0)
    v=x-a;mat=v.T@v
    return a,b,t.linalg.solve(mat+mat.diag().mean()*.01*t.eye(384,device=D),v.T@(z-b))
def translate(f,v):return (v-f[0])@f[2]+f[1]
def menu(z,w,p):return (z.unsqueeze(-2)*w['ff_out.weight'][p['menu']]).sum(-1)
def derivatives(c,l,p):
    # d log p_i / d residual along edit i, and both cross-target derivatives.
    t0=tick()
    w=c.w;v=hidden(c,l);delta=direction(w,p)*1.28
    slopes=[];tim=[]
    for dose in (0.,1.):
        with t.enable_grad():
            q=(v[None]+dose*delta).requires_grad_(True)
            z=c.suffix(l,q)
            logits=nn.linear(z,w['ff_out.weight'])
            logp=logits.log_softmax(-1).gather(2,p['menu'][None].expand(2,-1,-1))
            ds=[]
            for j in range(2):
                g,=t.autograd.grad(logp[:,:,j].sum(),q,retain_graph=not j)
                ds.append((g*delta).sum(-1).T)
            slopes.append(t.stack(ds,-1))
        tim.append(tick()-t0)
    half=c.suffix(l,v[None]+delta*.5)
    gain=selected(w,half,p['menu'])-selected(w,c.clean,p['menu'])
    return t.stack(slopes).double(),gain.transpose(0,1),tim
def fidelity(c,l,p,f):
    st=tick()
    v=hidden(c,l)
    codes,r=encode(f,v)
    a=r[0];idx=codes[0].argmax(1)
    knock=codes[0].amax(1,True)*f[4][0,idx]*f[1]
    restored=a-knock+(v-a)
    z=c.suffix(l,t.cat([r,t.stack([f[0].expand_as(v),a-knock,restored,v-knock])]))
    atarget=p['menu'].gather(1,p['y'][:,None])
    scores=t.cat([selected(c.w,b,atarget) for b in z.split(2)]).squeeze(-1)
    base=selected(c.w,c.clean,atarget).flatten()
    ix=ar(len(v)).view(3,3,256)[:,2].flatten()
    m=(base-scores)[:,ix].view(7,3,256).mean(2)
    mse=(r[:,ix]-v[ix]).square().mean((1,2))/(v[ix]-f[0]).square().mean()
    align=t.stack([(f[4][i]@f[4][j].T).max(1).values.mean() for i,j in ((0,1),(1,2),(0,2))])
    parity=(scores[5]-scores[6]).abs().max()
    assert parity<.0005
    return dict(ce=m,mse=mse,alignment=align,restore=parity,seconds=tick()-st)
