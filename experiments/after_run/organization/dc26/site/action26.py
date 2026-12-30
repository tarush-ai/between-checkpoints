from engine26 import *
hooks=(5,11)
names=('copy','retrieval','language')
def prompts(bank,parts):
    # [task, panel, family, request]. The source menu order stays fixed across requests.
    nq=len(parts)*256
    xs=[];tokens=[];truth=[];loc=[]
    f=(T(parts,I)[:,None]*128+ar(128)).flatten()
    for j in range(3):
        if j<2:
            u=t.rand((512,48000),device=D,generator=gen(260101+j)).topk(48,1).indices[f]+32
            a,b,m=(9,20,8) if not j else (7,17,3)
            if j==1:u[:,b-1]=u[:,a-1]
            v=u[:,:32].clone();v[:,0]=50279
            s=v[:,None].expand(-1,2,-1).clone()
            s[:,0,-m:]=u[:,a-m:a];s[:,1,-m:]=u[:,b-m:b]
            pair=u[:,[a,b]]
            assert t.equal(s[:,0,:-m],s[:,1,:-m])
        else:
            v=bank['language'][f].long()&65535
            s=v[:,:,:32];pair=v[:,:,32];a,b=9,20
        assert (pair[:,0]!=pair[:,1]).all()
        order=ar(2)[None,:]^t.randint(2,(512,1),generator=gen(260135+j),device=D)[f]
        xs.append(s[ar(len(f))[:,None],order].flatten(0,1))
        tokens.append(pair.repeat_interleave(2,0))
        truth.append(order.flatten())
        loc.append(T([a,b],I).expand(nq,-1))
    x=t.cat(xs);options=t.cat(tokens);y=t.cat(truth)
    assert x.unique(dim=0).size(0)==len(x)
    # Fixed one-to-one other-task placebo. Each target is unrelated to its edit menu.
    spare=x.roll(nq,0);alt=options.roll(nq,0).gather(1,y.roll(nq,0)[:,None]).squeeze(1)
    return dict(x=x,menu=options,y=y,where=t.cat(loc),spare=spare,alt=alt,n=nq)
def hidden(c,l):
    return c.post[l]+nn.linear(c.prod[l],params(c.w,l)[0])
def direction(w,p):
    return nn.normalize(w['ff_out.weight'][p['menu']]*w['ln_f.weight'],dim=-1).transpose(0,1)
def mass(c,l,p):
    j=l+1
    z=norm(c.before[j],c.w[f'blocks.{j}.attn_norm.weight'])
    q,k,_=nn.linear(z,c.w[f'blocks.{j}.att_proj.weight']).view(len(z),3,12,32).unbind(1)
    a,b=q.chunk(2,-1)
    qr=t.cat((a*c.c-b*c.r,a*c.r+b*c.c),-1)
    score=(c.g[j][0]*qr[:,:,None]).sum(-1)
    prob=t.cat([score,(q*k).sum(-1,True)],-1).div(32**.5).softmax(-1)
    return prob.gather(2,p['where'][:,None].expand(-1,12,-1))
def selected(w,z,idx):
    a=nn.linear(z,w['ff_out.weight']).double()
    values=a.gather(-1,idx.expand(*a.shape[:-1],idx.shape[-1]))
    return values-a.logsumexp(-1,keepdim=True)
def full(w,p,l,step,c):
    ids=t.cat([ar(4)+p['n']*i for i in range(3)])
    x=p['x'][ids]
    errs=[]
    for j in range(3):
        def edit(k,which,x):
            if k==l and which=='write' and j<2:
                x=x.clone()
                x[:,-1]+=step[j,ids]
            return x
        y,_=passnet(w,x,edit,False,True)
        ref=nn.linear(y[:,-1],w['ff_out.weight']).double()
        out=c.clean if j==2 else c.suffix(l,hidden(c,l)+step[j])
        ours=nn.linear(out[ids],w['ff_out.weight']).double()
        errs.append(t.stack([(ref-ours).abs().max(),(ref.log_softmax(-1)-ours.log_softmax(-1)).abs().max()]))
    return t.stack(errs)
def oracle(w,p,l,c,sp,scale,check=True):
    v=hidden(c,l);q=hidden(sp,l)
    delta=direction(w,p)*scale
    assert (delta.norm(dim=2)-scale).abs().max()<1e-5
    z=c.suffix(l,v[None]+delta)
    h0=sp.suffix(l,q[None]+delta)
    empty=c.suffix(l,v)
    y=p['y'];opt=p['menu'];gold=opt.gather(1,y[:,None]).squeeze(1)
    # Both calibrated and alternative actions, no-op and spare on the same rows.
    raw=[];wrt=w['ff_out.weight']
    for ix in ar(len(v)).split(192):
        a=nn.linear(t.cat([c.clean[None,ix],z[:,ix],empty[None,ix]]),wrt).double()
        lg=a.log_softmax(-1)
        b=nn.linear(t.cat([sp.clean[None,ix],h0[:,ix]]),wrt).double().log_softmax(-1)
        ans=lg.gather(-1,opt[ix][None].expand(4,-1,-1))
        d=ans[1:3]-ans[0]
        utility=d.gather(-1,y[ix][None,:,None].expand(2,-1,-1)).squeeze(-1)
        margin=utility*2-d.sum(-1)
        spare=b.gather(-1,p['alt'][ix][None,:,None].expand(3,-1,-1)).squeeze(-1)
        harm=spare[:1]-spare[1:]
        tv=(lg[1:3].exp()-lg[0].exp()).abs().sum(2)*.5
        clean=ans[0].gather(1,y[ix,None]).squeeze(1)
        gap=2*clean-ans[0].sum(-1)
        err=(lg[3]-lg[0]).abs().amax(1)
        raw.append(t.stack([utility.T,margin.T,harm.T,tv.T,ans[0],t.stack([gap,clean],1),
            t.stack([err,spare[0]],1)],-1))
    out=t.cat(raw)
    assert out.isfinite().all() and out[:,0,6].max()<.0005
    parity=full(w,p,l,delta,c) if check else T([0.])
    assert parity.max()<.0005,parity
    return out,parity
def competence(x,y):
    # Per task, panel and direction
    m=t.stack([x[:,0,5][y==k].view(3,-1,128) for k in (0,1)],-1)
    return t.stack([(m>0).double().mean(2),m.mean(2),m.std(2)/128**.5],-1)
def labels(x):
    gain,margin,harm,tv=x[:,:,:4].unbind(-1)
    safe=harm<=.0005
    value=t.where(safe,gain,-gain.neg().clamp_min(.001))
    return t.cat([value,t.zeros_like(value[:,:1])],1),safe
