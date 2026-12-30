"""One full native deletion per address and bank. Control effects are shared across rows."""
from cue25 import *
def match(c,l,ids):
    z=c.prod[l][:,ids].double()
    s=t.stack([z.abs().mean(0),z.std(0),params(c.w,l)[0][:,ids].double().norm(dim=0)],1).clamp_min(1e-10).log()
    distance=(s[:,None]-s[None]).square().sum(2)
    distance.fill_diagonal_(t.inf)
    near=distance.argsort(dim=1,stable=True)[:,:4]
    rand=t.rand(distance.shape,generator=gen(258000+l),device=D)
    rand.fill_diagonal_(-1)
    rand.scatter_(1,near,-1)
    return near[:,0].clone(),rand.argmax(1),(s-s[near[:,0]]).abs().amax(1)
def edits(c,p,l,u,tv):
    n=len(p['sign']);w=c.w
    z=c.clean
    vocab=w['ff_out.weight']
    vec=(vocab[p['target']]-vocab[p['foil']]).repeat(2,1)
    clean=(z*vec).sum(-1)
    b=nn.linear(z[:n],vocab).softmax(-1) if tv else None
    outputs=[];variation=[]
    for idx in u.split(24):
        y=c.remove(l,idx)
        delta=(clean-(y*vec).sum(-1)).double()
        outputs.append(t.stack([delta[:,:n],-delta[:,n:]],-1))
        if tv:
            v=t.zeros(len(idx),device=D,dtype=F)
            for ix in ar(n).split(32):
                post=nn.linear(y[:,ix],vocab).softmax(-1)
                v+=(post-b[ix]).abs().sum((-1,-2)).double()
            variation.append(v/(2*n))
    return t.cat(outputs),t.cat(variation) if tv else None,t.stack([clean[:n],-clean[n:]],1).double()
def run(item):
    w=weights(29052);frame=prior('census');mask=visible()
    ctrl=End(w,prompts(20,0)[0]['x'])
    inputs=[prompts(20,s) for s in [5,6]]
    caches=[[End(w,p['x']) for p in pair] for pair in inputs]
    assert t.cat([p['x'][:256] for p,_ in inputs]).unique(dim=0).size(0)==512
    blocks=[];result=[];example=[];priv={}
    for l in range(16):
        ix=mask[l].nonzero().flatten()
        ids=ix+1536*l
        near,rand,err=match(ctrl,l,ix)
        assert (near!=rand).all()
        good=err<=.7
        measurements=[];clean=[];tvs=[]
        for panels,cache in zip(inputs,caches):
            native,tv,base=edits(cache[0],panels[0],l,ix,True)
            other,_,_=edits(cache[1],panels[1],l,ix,False)
            diff=native.mean(-1)
            m=t.stack([diff,diff-diff[near],diff-diff[rand],native[:,:,0],native[:,:,1],other.mean(-1)],2)
            measurements.append(m);tvs.append(tv)
            clean.append(t.stack([base.mean(0),base.std(0)/16,(base>0).double().mean(0)]))
        z=t.stack(measurements,1);tv=t.stack(tvs,1);cal=t.stack(clean)
        assert (cal[:,0]-4*cal[:,1]>.275).all() and (cal[:,2]>=.75).all() and z.isfinite().all()
        mu=z.mean(2);se=z.std(2)/16
        def decision(c):
            def sign(s):
                lower=s*mu-c*se
                test=(lower[:,:,:3].amin(2)>.02)&(lower[:,:,3:5].amin(2)>.002)&(lower[:,:,1:3].amin(2)>mu[:,:,5].abs()+c*se[:,:,5])
                return test.all(1)&good
            return sign(1).long()-sign(-1).long()
        primary=decision(5.5);weak=decision(4);pt=decision(0)
        never=~frame['ever'][ids]
        for label,grp in [('never',never),('fragments',frame['ever'][ids]&~frame['primary'][ids]),('episodes',frame['primary'][ids])]:
            eligible=grp&good
            if not grp.any():continue
            result.append(dict(layer=l,group=label,n=grp.sum(),eligible=eligible.sum(),strict=(primary[grp]!=0).sum(),plus=(primary[grp]==1).sum(),minus=(primary[grp]==-1).sum(),
               four=(weak[grp]!=0).sum(),point=(pt[grp]!=0).sum(),tv=tv[grp].mean(),max_effect=mu[grp,:,0].abs().amin(1).max()))
        key=mu[:,:,0].abs().amin(1)
        example_mask=(primary!=0)|(weak!=0)|((pt!=0)&never)
        if never.any():example_mask[key.masked_fill(~never,-1).argmax()]=True
        for a in example_mask.nonzero().flatten().tolist():
            example.append(dict(address=ids[a],match=ids[near[a]],random=ids[rand[a]],error=err[a],never=never[a],mean=mu[a],se=se[a],tv=tv[a],point=pt[a],four=weak[a],strict=primary[a]))
        priv[l]=dict(ids=ids,near=near,random=rand,err=err,mu=mu,se=se,tv=tv,decision=primary)
        blocks.append(t.stack([ids,good.long(),never.long(),primary,weak,pt],1))
        print('layer',l,len(ix),int(good.sum()),int((primary!=0).sum()),int((primary[never]!=0).sum()),flush=True)
    x=t.cat(blocks);assert len(x)==23521 and t.equal(x[:,0],mask.flatten().nonzero().flatten())
    totals=[]
    for name,sel in [('all',x[:,0]>=0),('never',x[:,2]==1),('ever',x[:,2]==0)]:
        totals.append(dict(name=name,n=sel.sum(),eligible=x[sel,1].sum(),pos=(x[sel,3:]==1).sum(0),neg=(x[sel,3:]==-1).sum(0)))
    return dict(totals=totals,cells=result,examples=example,clean=cal),priv
