from tokens import *
words=src('nouns')
def sample(words,starts):
    x,n=encode([s+' the '+w+a for s in starts for w in words for a in ('','s')])
    assert n.unique().numel()==1
    return x
tr=sample(words[:64],['Recently','Sometimes','Currently'])
te=sample(words[96:],['Still'])
sizes=I(list(map(int,src('sizes')['trials'])))
sg=T([1.,-1.])
def detach(x):
    return x*t.rsqrt(x.square().mean(-1,True)+1e-6).detach()
def rank(w,d):
    x=w['wte.weight'][tr].requires_grad_()
    ps=[]
    for i in range(16):
        q,k,v=[b.view(*tr.shape,12,32).transpose(1,2) for b in F.linear(detach(x)*W(w,i,'attn_norm'),W(w,i,'att_proj')).chunk(3,2)]
        z=F.scaled_dot_product_attention(oracle.rope(q.detach()),oracle.rope(k.detach()),v,is_causal=True)
        h=x+F.linear(z.transpose(1,2).reshape_as(x),W(w,i,'attn_out'))
        u,g=F.linear(detach(h)*W(w,i,'ff_norm'),W(w,i,'ff_proj')).chunk(2,2)
        raw=u*g*g.sigmoid().detach()
        p=.5*(raw+raw.detach());ps.append(p)
        x=h+F.linear(p,W(w,i,'ff_out'))
    y=((detach(x[:,-1])@d).view(-1,2)*sg)
    err=agree(y.detach(),(oracle.rms(forward(w,tr)[:,-1])@d).view(-1,2)*sg,.001)
    grad=t.autograd.grad(y.sum(),ps)
    prod=t.stack([z.detach() for z in ps])
    val=((prod-prod[:,A(len(tr))^1])*t.stack(grad)).mean(1).sum(1)
    return val.abs().masked_fill(~mask,-t.inf).flatten().argsort(descending=True),prod.mean(1),err
def one(k,w):
    global frozen
    d=(w['ff_out.weight'][I([d0,d1])]*sg[:,None]).sum(0)*w['ln_f.weight']
    order,means,err=rank(w,d)
    if k==29052:frozen=order
    gen=t.Generator(device=gpu).manual_seed(760)
    # Randomize within eligible units in each layer. Excluded addresses are never intervened on.
    rnd=t.rand(mask.shape,device=gpu,generator=gen).masked_fill(~mask,t.inf)
    pos=mask.long().cumsum(1)-1
    sh=rnd.argsort(1).gather(1,pos.clamp_min(0))
    flags=[]
    for r in [frozen,order]:
        z=(r.argsort()[None,:]<sizes[:,None]).view(-1,16,1536)
        # scatter permutation, no collisions into excluded units
        new=t.zeros_like(z)
        i,u=mask.nonzero(as_tuple=True);new[:,i,sh[i,u]]=z[:,i,u]
        flags.extend([z,~z,new,~new])
    flags=t.cat([t.ones_like(mask[None]),t.zeros_like(mask[None]),*flags])|~mask
    allout=[]
    for keep in flags.split(12):
        x=w['wte.weight'][te].repeat(len(keep),1,1)
        for i in range(16):
            _,p,h,*_=oracle.block(w,i,x,record=True)
            p=t.where(keep[:,None,None,i],p.view(len(keep),len(te),te.size(1),1536),means[i]).view_as(p)
            x=h+F.linear(p,W(w,i,'ff_out'))
        allout.append((oracle.rms(x[:,-1])@d).view(len(keep),-1,2)*sg)
    vals=t.cat(allout)
    denom=(vals[0]-vals[1]).mean(-1)
    residual=(vals[2:]-vals[1]).mean(-1)
    den=denom.mean().double()
    safe=den.sign()*den.abs().clamp_min(1e-9) if den!=0 else den+1e-9
    ratios=residual.mean(1)/safe
    infl=ratios[:,None]+(residual-ratios[:,None]*denom)/safe
    return dict(n=len(denom),competence=ci(vals[0],2),gap=ci(denom,2),sizes=sizes,curve=ci(infl.T,3.4).view(2,4,-1,3),agreement=err)
d0=d['Ġis'];d1=d['Ġare']
run(one,dates=list(reversed(M['model_dates'])))
