from lib import *
natural=arr('fresh').long()
pan=arr('panel').long()[:,:32]
oldratio=T(src('old')['spike']['ref'])
trios=[]
def sinks(w):
    conditions=[];facts=[]
    for mode,L in enumerate([64,32,128,64,64,64]):
        ids=natural[:128,:L].clone()
        if mode==3:ids[:,0]=50279
        if mode==4:ids=ids.gather(1,t.rand(ids.shape,device=gpu,generator=t.Generator(device=gpu).manual_seed(752)).argsort(1))
        if mode==5:ids[:,0]=253
        tri=t.ones(L,L,dtype=t.bool,device=gpu).tril()
        assert ((tri.float()/tri.sum(-1,True)).mean(0).max()<=.30)
        y=w['wte.weight'][ids];flags=[]
        for i in range(16):
            y,n,h,q,k,*_=oracle.block(w,i,y,record=True)
            attn=((q@k.transpose(-2,-1)/32**.5).masked_fill(~tri,-t.inf)).softmax(-1)
            v,j=attn.mean(2)[:,:,:L//2].max(2)
            flags.append(v>.3)
        flags=t.cat(flags,1)
        conditions.append(flags.float().mean(0))
        facts.append(ci(flags.float().mean(1)))
    rates=t.stack(conditions)
    all6=(rates>.5).all(0)
    return dict(recurring=all6.nonzero().flatten(),n=all6.sum(),rates=t.stack(facts),per_condition=(rates>.5).sum(1))
def spikes(w):
    xs=natural[:256,:64]
    x=w['wte.weight'][xs];ys=[];med=[]
    for i in range(16):
        x=oracle.block(w,i,x)
        ys.append(x);med.append(x.abs().flatten(1).median(1).values)
    m=t.stack(med,1)
    idx=ys[9][128:192].abs().amax(1).mean(0).topk(3).indices
    q=ys[9][192:,0][:,idx]
    ratio=(q[:,1:]/q[:,:1]).median(0).values
    if not trios:trios.extend([(I([315,14,367]),oldratio),(idx,ratio)])
    results=[]
    clean=logits(w,x[:128,-1]).log_softmax(-1)
    def remove(units):
        h=ys[9][:128].clone()
        h[:,:,units]=0
        lp=vocabulary(w,layers(w,h,10)).log_softmax(-1)
        return (clean.exp()*(clean-lp)).sum(1)
    for ix,r in trios+[(idx,ratio)]:
        z=t.stack([h[:128,:,ix] for h in ys],1)
        a=z[:,:,0];mag=z.abs()/m[:128,:,None,None]
        joint=(mag[:,:,0]>100).all(-1)&(z.abs().argmax(2)==0).all(-1)
        stable=((a[:,:,1:]/a[:,:,:1]/r-1).abs()<.2).all(-1)
        transient=(a.abs()>a[:,[0,15]].abs().amax(1,True)).all(-1)
        rare=((mag>100).all(-1).sum(2)<=3)
        event=(joint&stable&transient&rare)[:,6:14].all(1)
        ix0=A(384);ctrl=ix0[~t.isin(ix0,ix)][:3]
        cost=remove(ix)
        results.append(dict(units=ix,ratio=r,events=event.sum(),kl=ci(cost,3),excess=ci(cost-remove(ctrl),3)))
    return results
def geometry(w):
    x=w['wte.weight'][pan]
    PR=[];TV=[];paths=[];maps=[]
    gen=t.Generator(device=gpu).manual_seed(572)
    for i in range(16):
        old=x;norm=W(w,i,'attn_norm')
        q,k,v=[u.view(-1,32,12,32).transpose(1,2) for u in F.linear(oracle.rms(x)*norm,W(w,i,'att_proj')).chunk(3,-1)]
        Q=oracle.rope(q);K=oracle.rope(k)
        prob=lambda q,k:((q[:,:,-1:]*k).sum(-1)/32**.5).softmax(-1)
        attn=prob(Q,K)
        h=F.scaled_dot_product_attention(Q,K,v,is_causal=True)
        x=ffn(w,i,x+F.linear(h.transpose(1,2).reshape(len(pan),32,384),W(w,i,'attn_out')))
        O=W(w,i,'attn_out').T.view(12,32,384);V=W(w,i,'att_proj')[768:].view(12,32,384)
        OV=O.mT@V;scale=OV.norm(dim=(1,2));U=OV/scale[:,None,None]
        if i:
            H=prev@prev.mT;G=U.mT@U
            c2=H.flatten(1)@G.flatten(1).T
            var=(H.square().sum((1,2))-1/384)[:,None]*(G.square().sum((1,2))-1/384)[None]*2/(383*386)
            z=(c2-1/384)/var.sqrt()
            co=unit(write[:,:64].norm(dim=-1).mean(-1))@unit(h[:64,:,-1].norm(dim=-1).T).T
            maps.append(t.stack([z,oldscale[:,None].expand_as(z).log(),scale[None].expand_as(z).log(),co]).flatten(1))
            vv=[]
            for b in range(64,576,64):
                raw=write[:,b:b+64]*t.rsqrt(old[b:b+64].square().mean(-1,True)+1e-6)[None]*norm
                inp=t.einsum('brt,wbtd->rwbd',attn[b:b+64],raw)
                size=((inp.flatten(1,2)@V.mT)@O).view(12,12,64,384).norm(dim=-1)
                vv.append(t.stack([size,size/(inp.norm(dim=-1)*scale[:,None,None]).clamp_min(1e-20)]).transpose(1,2))
            paths.append(t.cat(vv,-1).flatten(1,2))
        prev=U;oldscale=scale
        write=(h.transpose(0,1).flatten(1,2)@O).view(12,len(pan),32,384)
        for side,pre,rot in [(0,q,Q),(1,k,K)]:
            fit=pre[:64].transpose(0,1).flatten(1,2);fit=fit-fit.mean(1,True)
            pc=t.linalg.eigh(fit.mT@fit).eigenvectors[:,:,-1][None,:,None]
            for u in [pre,rot]:
                g=u[64:].reshape(16,32,12,32,32).transpose(1,2).flatten(2,3)
                g=g-g.mean(2,True)
                C=g.mT@g
                PR.append(C.diagonal(dim1=2,dim2=3).sum(-1).square()/C.square().sum((2,3)))
            z0=pre if side else pre[:,:,-1:]
            coef=(z0*pc).sum(-1,True)
            tv=[]
            for d0 in [pc,unit(t.randn(z0.shape,device=gpu,generator=gen))]:
                pred=prob(Q,oracle.rope(pre-coef*d0)) if side else prob(oracle.rope(pre-coef*d0),K)
                tv.append((pred-attn).abs().sum(-1)*.5)
            TV.append((tv[0]-tv[1])[64:])
    M0=t.stack(maps,1);Z=M0[0].flatten()
    if not matched:
        near=t.cdist(M0[1:].permute(1,2,0).contiguous(),M0[1:].permute(1,2,0).contiguous())
        neutral=M0[0].abs()<1
        for s in [1,-1]:
            idx=((s*M0[0]>=2)&neutral.any(1,True)).flatten().nonzero().flatten()
            ctrl=near.masked_fill(~neutral[:,None],t.inf).argmin(-1).flatten()[idx]+idx//144*144
            matched.append((idx,ctrl))
    out=t.cat(paths,1)
    res=[]
    for j,k in matched:
        main=out[:,j].mean(1);ctrl=out[:,k].mean(1)
        r=(main/ctrl-1).T
        res.append(dict(n=len(j),ratio=t.stack([ci(s,3.9) for s in r.chunk(2)]),mean_z=Z[j].mean()))
    pr=t.stack(PR).view(16,2,2,16,12).mean((0,4))
    tv=t.stack(TV).view(16,2,512,12).mean((0,3)).T
    return dict(pr=pr,tv=t.stack([ci(y,3.9) for y in tv.chunk(2)]),tails=t.stack([(s*Z>=2).sum() for s in [1,-1]]),path=res)
matched=[]
run(lambda k,w:dict(sink=sinks(w),spikes=spikes(w),**geometry(w)),dates=list(reversed(M['model_dates'])))
