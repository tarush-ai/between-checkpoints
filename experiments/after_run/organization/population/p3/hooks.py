"""Position-of-use adjoints, all eligible addresses, no modification of trainer gradients."""
from contextlib import ExitStack
def sliced(w):
    parts=[]
    for b,j in enumerate(members):
        a,d,_=keys(b)
        u,g=w[a].chunk(2)
        parts.append(t.stack([u[j],g[j],w[d].T[j]],1))
    return t.cat(parts)

def capture(tr,which):
    return sliced({n.removeprefix('transformer.'):tr.optim.state[p][which] for n,p in tr.model.named_parameters()})

def split_product(a,b):
    # BF16 GEMM operands, accumulated anew in double. a:[48,L,n], b:[48,L,384].
    return t.stack([a[:,s].flatten(0,1).double().T@b[:,s].flatten(0,1).double()
                   for s in (slice(0,1),slice(1,8),slice(8,None))])

def observe(tr,batch0,step):
    import native
    mask=batch0["instance_mask"][:,None]&(ar(2048)<2047)
    class Sink:
        def take(self,*_):pass
    tap=native.Taps(tr,mask,Sink(),lambda stage:None)
    result={}
    def hook(b,slot):
        j=members[b]
        which=t.cat([j,j+1536]) if slot==0 else j
        def forward(module,args,out):
            assert out.dtype==t.bfloat16 and out.shape[:2]==(48,2048)
            a=args[0].detach().to(t.bfloat16)
            # Reader receives the normalized input, writer receives only admissible products.
            src=a if slot==0 else a.index_select(-1,j)
            mu=0 if (b,slot,0) not in result else 1
            def take(g):
                assert g.dtype==t.bfloat16 and (b,slot,mu) not in result
                gg=g.detach()
                if slot==0:gg=gg.index_select(-1,which)
                assert not gg[~mask[48*mu:48*(mu+1)]].any()
                result[b,slot,mu]=split_product(gg,src) if slot==0 else split_product(src,gg)
            out.register_hook(take)
        return forward
    with ExitStack() as stack:
        stack.callback(tap.close)
        tap.arm()
        for b,m in enumerate(tr.model.transformer.blocks):
            for slot,module in enumerate([m.ff_proj,m.ff_out]):
                stack.callback(module.register_forward_hook(hook(b,slot)).remove)
        loss=step()
    assert len(result)==64 and tap.stages==["clip","step"] and t.equal(t.stack(tap.sums)/196608,t.stack(tap.div))
    def gather(values):
        return sliced({n.removeprefix('transformer.'):v for (n,_),v in zip(tr.model.named_parameters(),values)})
    g,g1,q=map(gather,(tap.g,tap.g1,tap.q))
    assert t.equal(q,g*tap.c)
    group=tr.optim.param_groups[0]
    assert (group['weight_decay'],*group['betas'],group['eps'],group['lr'])==(.05,.9,.95,1e-8,tap.eta)
    fd0,part=inputs['observation']
    blob=bytearray(os.pread(fd0,part["size"],0))
    assert sha(blob)==part['sha256']
    buf=t.frombuffer(blob,dtype=t.uint8).cuda()
    def column(n,dtype):
        spec=doc('wire')['update'][n]
        return buf[spec['offset']:spec['offset']+spec['bytes']].view(dtype).reshape(spec['shape'])
    telem=column("T512",t.uint8).flatten()[:256].view(F)
    assert t.equal(column("M",t.uint8).bool().view_as(mask),mask)
    assert t.equal(column("CE",t.float32).view(96,-1),t.cat(tap.ce))
    assert t.equal(telem[:7],t.stack([v.double().reshape(()) for v in [*tap.sums,*tap.div,T(1),tap.norm,tap.c]]))
    assert t.equal(column("grad",t.float32).view(3,-1)[:,ids].T,norm(g.double()).float())
    split=t.stack([t.cat([t.stack([*result[b,0,mu].chunk(2,1),result[b,1,mu]],2) for b in range(16)],1) for mu in range(2)])
    measured=t.stack([g1.double(),g.double()-g1.double()])
    raw0=split.sum(1)
    err=(measured-raw0).abs()
    envelope=.0041*raw0.abs()+3e-5*raw0.abs().amax(-1,True)+2e-7*g1.double().abs()[None]+1e-14
    clipped=split.sum(0)*tap.c.double()
    rem=q.double()-clipped.sum(0)
    support=(err<=envelope).all((0,2,3))&(norm(rem)<=.01*norm(q.double())+1e-12).all(1)
    assert support.double().mean()>.95
    counts=t.stack([mask[:,0].sum(),mask[:,1:8].sum(),mask[:,8:].sum()])
    f=frame()
    sample=t.searchsorted(ids,(B[:,None]*1536+f['random'][:,:2]).flatten())
    return loss,dict(support=support,afterClip=q,sources=t.stack([clipped[0],clipped[1:].sum(0)]),
        remainder=rem,lr=T(tap.eta),counts=counts,clip=tap.c,norms=clipped.flatten(2).norm(dim=2).T,
        audit=split[:,:,sample],ce=t.cat(tap.ce),error=(err/envelope).amax((0,2,3)))

def crossed(tr,batch,obs,k):
    """Independent adjoints on an exact microbatch. Never call backward on parameters or take an optimizer step."""
    f=frame()
    j=f['random'][:,:2]
    operands={}
    t0=clock()
    class End(Exception):pass
    def capture(b,i):
        def hook(module,args,out):
            operands[b,i]=(args[0].detach().to(t.bfloat16),out)
        return hook
    loss=tr.loss_fn
    cell=dict(zip(loss.__code__.co_freevars,loss.__closure__))['cross_entropy_loss']
    original=cell.cell_contents
    audits=[]
    def audit(*args,**kwargs):
        ce=original(*args,**kwargs)[0].view(48,2047)
        assert t.equal(ce,obs['ce'][:48])
        # Target at predictor zero versus all successors at predictors 1..2046.
        for take in [slice(0,1),slice(1,None)]:
            adj=t.autograd.grad(ce[:,take].sum()/196608,[pair[1] for pair in operands.values()],retain_graph=True)
            a=dict(zip(operands,adj))
            data=[]
            for b in range(16):
                up=a[b,0].index_select(-1,t.cat([j[b],j[b]+1536]))
                val=operands[b,1][0].index_select(-1,j[b])
                s=split_product(up,operands[b,0][0])
                data.append(t.stack([*s.chunk(2,1),split_product(val,a[b,1])],2))
            audits.append(t.cat(data,1))
        raise End
    with ExitStack() as st:
        st.callback(setattr,cell,'cell_contents',original)
        cell.cell_contents=audit
        for b,m in enumerate(tr.model.transformer.blocks):
            for i,module in enumerate([m.ff_proj,m.ff_out]):
                st.callback(module.register_forward_hook(capture(b,i)).remove)
        try:
            tr.train_micro_batch({n:x[:48] for n,x in batch.items()},196608)
        except End:pass
    assert len(audits)==2
    a=t.stack(audits)
    assert not a[0,1:].any() and not a[1,0,-2:].any()
    actual=obs['audit'][0]
    gap=norm((actual-a.sum(0)).flatten(2))
    scale0=norm(a.flatten(3)).sum(0)
    rel=gap/(scale0+1e-14)
    passed=(rel<.03).all(0)
    assert all(p.grad is None or not p.grad.requires_grad for p in tr.model.parameters())
    publish('audit'+str(k),dict(units=j,norms=norm(a.flatten(3)),relative=rel,supported=passed),
           dict(W=k,seconds=clock()-t0,coverage=passed.sum(),total=len(passed),error=dist(rel),
            earlyUseLaterTarget=dist(norm(a[1,0].flatten(1))[passed]),scope='first 48 rows, two uniform units per block'))
    return passed

