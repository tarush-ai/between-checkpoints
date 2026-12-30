"""Signed tails and lexical concentration. Same host splits as Dolma batches 2 and 5."""
from lastpos import *
rules=src('roles')['rules']
labels=src('roles')['labels']
lut=T([[word.strip().lower() in r.split() for r in rules.values()]+[word.strip().isdigit()] for word in src('vocab')])
fresh=arr('fresh').long()
natural=arr('orig')[:128,:64].long()
panel=arr('panel').long()
sp=src('before')['states']
fixed=[]
def spikes(w,k):
    x=w['wte.weight'][natural];hs=[]
    for i in range(16):
        x=oracle.block(w,i,x)
        hs.append(x)
    z=t.stack(hs,1)
    med=z.abs().flatten(2).median(-1).values
    # Original all-channel rarity constraint.
    rare=((z.abs()>100*med[...,None,None]).any(-1).sum(2)<=3)
    results=[]
    for v in sp[str(k)]['spikes']:
        r=T(v['ratio']);h=z[...,I(v['units'])]
        a=h[:,:,0]
        stable=((a[:,:,1:]/a[:,:,:1]/r-1).abs()<.2).all(-1)
        both=(a.abs()>100*med[:,:,None]).all(-1)&(h.abs().argmax(2)==0).all(-1)
        trans=(a.abs()>a[:,[0,15]].abs().amax(1,True)).all(-1)
        event=(both&stable&trans&rare)[:,6:14].all(1).sum()
        assert event<=v['events']
        results.append([event,v['events']])
    return results

def poles(w):
    x=t.cat([fresh[:384,:64],fresh[1792:2304,:64]])
    h=w['wte.weight'][x]
    ranks=[];strength=[];data=[];words=[]
    for i in range(7):
        h,p,*_=oracle.block(w,i,h,record=True)
        val,pos=t.stack([p[:,2:],-p[:,2:]]).max(2)
        tok=x[None].expand(2,-1,-1).gather(2,pos+2)
        v,j=val[:,:384].topk(48,1)
        freq=lut[tok.gather(1,j)].float().mean(1)
        prob,role=freq.max(-1)
        score=prob.amin(0).masked_fill((role[0]==role[1])|~mask[i]|(v.mean(1)<=0).any(0),-1)
        ranks.append(score);strength.append(v.mean(1));words.append(role)
        a,b=val[:,384:].topk(64,1)
        data.append((a,tok[:,384:].gather(1,b)))
    rank=t.cat(ranks)
    ids=t.cat(words,1)
    def strongest(allow):
        ix=rank.masked_fill(~allow,-1).argmax()
        return (int(ix),ids[:,ix])
    targets=[strongest(rank>0),strongest((ids[0]==1)&(ids[1]==2))]
    if not fixed:fixed.extend(targets)
    out=[]
    for idx,r in fixed+targets:
        i,u=divmod(idx,1536)
        if not mask[i,u]:out.append(dict(idx=-1,role=r,bounds=t.zeros((2,3,3),device=gpu)));continue
        a,tok=data[i];s=strength[i]
        near=(s-s[:,u:u+1]).abs().masked_fill(~mask[i]|(A(1536)==u),t.inf).topk(10,largest=False).indices
        rows=[]
        for j in range(2):
            y=lut[tok[j,:,u],r[j]].float()
            opp=lut[tok[1-j,:,u],r[j]].float()
            oth=lut[tok[j,:,near[j]],r[j]].float().mean(1)
            # Disjoint host split. Descriptive precision, contrasts. No rank-paired SE.
            rows.append(t.stack([y.mean(),opp.mean(),oth.mean()]))
        out.append(dict(idx=idx,role=r,bounds=t.stack(rows),both=(a[:,:,u]>0).all()))
    return out
def ranks(x):
    v=x[:,:,None]-x[:,None,:]
    return unit(v.sign().sum(-1))
def lexical(w):
    g=t.Generator(device=gpu).manual_seed(515)
    x=panel[128:1664,:64]
    assert x.shape==(1536,64)
    freq=t.stack([t.bincount(y[384:].flatten(),minlength=50304)/24576 for y in x.chunk(2)])
    result=[]
    h=w['wte.weight'][x]
    for i in range(16):
        h,p,*_=oracle.block(w,i,h,record=True)
        if i not in (0,4,8,12,15):continue
        idx=t.rand(1536,device=gpu,generator=g).masked_fill(~mask[i],-1).topk(256).indices
        R=unit(t.randn(256,1536,device=gpu,generator=g)*mask[i])
        a,b=t.cat([p[:,:,idx],F.linear(p,R)],2).view(2,768,64,512).split(384,1)
        # unit x host x position
        a=a.permute(0,3,1,2).double()
        z=a-a.mean((2,3),True)
        keep=(A(384)!=z.abs().amax(-1).argmax(-1,True))
        aa=a[keep].reshape(2,512,383,64);z=aa-aa.mean((2,3),True)
        kurt=z.pow(4).mean((2,3))/z.square().mean((2,3)).square().clamp_min(1e-35)-3
        vals=[]
        for s in (1,-1):
            v,j=(s*b).max(2)
            sel=v.topk(20,1).indices
            tok=x.view(2,768,64)[A(2)[:,None,None],384+sel,j.gather(1,sel)]
            count=(tok[:,:,None]==tok[:,None]).sum(2)
            peak,pos=count.max(1)
            label=tok.gather(1,pos[:,None])[:,0]
            vals.append(peak/20-freq[A(2)[:,None],label])
        rho=lambda a,b:(ranks(a.reshape(4,256))*ranks(b.reshape(4,256))).sum(-1).view(2,2)
        result.append(rho(kurt,t.maximum(*vals)))
    return t.stack(result)
def depth(w):
    x=panel[72:120,:32]
    L=Cache(w,x,I([32]*len(x)))
    base=logits(w,L.h)
    gen=t.Generator(device=gpu).manual_seed(514)
    vals=[]
    layers=[r[0] for r in L.history]+[L.h]
    for i,(a,b) in enumerate(zip(layers,layers[1:])):
        d=a-b
        dirs=unit(t.cat([d[None],t.randn(2,*a.shape,device=gpu,generator=gen)]))*a.norm(dim=-1,keepdim=True)
        ed=t.cat([d[None],(dirs[:,None]*T([.05,.1,.2])[None,:,None,None]).flatten(0,1)])
        h=L.live(i+1,width=10,x0=(b+ed).flatten(0,1))
        vals.append(js(base.double(),logits(w,h).double()))
    v=t.stack(vals)
    late=v[8:].sum(0)/v.sum(0).clamp_min(1e-16)
    net=late[1:4]-(late[4:7]+late[7:])/2
    return dict(late=ci(late.T,3),net=net.T,margin=-base.topk(2).values.diff().flatten())
@t.no_grad()
def assess(k,w):
    return dict(spikes=spikes(w,k),poles=poles(w),lexical=lexical(w),depth=depth(w))
run(assess,dates=list(reversed(M['model_dates'])))
