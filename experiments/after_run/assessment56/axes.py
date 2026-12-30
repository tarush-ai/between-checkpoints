from tokens import *
srcs=Path('in_list').read_text().split('"')[1].split()
data=[]
for task in srcs:
    rows=[json.loads(s) for s in Path('in_'+task).read_text().splitlines()]
    seen=set();ss=[]
    for j in t.randperm(len(rows),device=gpu,generator=t.Generator(device=gpu).manual_seed(217)).tolist():
        pair=[rows[j]['sentence_'+w] for w in ['good','bad']]
        if seen.intersection(pair):continue
        seen.update(pair);ss.extend(pair)
        if len(ss)==1000:break
    assert len(ss)>=400
    data.append(encode([s.rstrip('.!? ') for s in ss]))
q,r=t.linalg.qr(t.randn(10,384,384,dtype=t.double,device=gpu,generator=t.Generator(device=gpu).manual_seed(239)))
Q=(q*r.diagonal(dim1=1,dim2=2).sign()[:,None,:]).float()
def check(w,U):
    b=data[0][0][:3,:16]
    v={}
    for k,p in w.items():
        if k=='wte.weight':v[k]=p@U
        elif k.endswith('norm.weight') or k=='ln_f.weight':v[k]=t.ones_like(p)
        elif 'blocks' in k and k.endswith('_out.weight'):v[k]=U.T@p
        else:
            gain='ln_f.weight' if k=='ff_out.weight' else k.replace('_proj','_norm').replace('att_norm','attn_norm')
            v[k]=(p*w[gain])@U
    return agree(vocabulary(w,forward(w,b)),vocabulary(v,forward(v,b)),.003)
def corr(a):
    x=a-a.mean(-2,True);s=T([1.,-1.]).repeat(x.size(-2)//2)
    return (x*s[:,None]).sum(-2)/x.norm(dim=-2).clamp_min(1e-10)/s.norm()
fixed={}
def one(k,w):
    results=[]
    for j,(x,n) in enumerate(data):
        weights=((A(x.size(1))<n[:,None])&(A(x.size(1))>0)).float()
        assert weights.sum(1).min()>0
        w0=weights/weights.sum(1,True)
        h=w['wte.weight'][x];features=[]
        for i in range(16):
            h=oracle.block(w,i,h)
            features.append((h*w0[:,:,None]).sum(1))
        z=t.stack(features);m=len(n)//4*2
        tr=z[:,:m].double();tr-=tr.mean(1,True)
        cov=tr.mT@tr
        y=T([1.,-1.]).repeat(m//2).double()
        beta=unit(t.linalg.solve(cov+.001*cov.diagonal(dim1=1,dim2=2).mean(1)[:,None,None]*t.eye(384,device=gpu), (tr.mT@y).unsqueeze(-1)).squeeze(-1)).float()
        sel=[];sign=[];scores=[]
        for i in range(11):
            vals=z if not i else z@Q[i-1]
            ct=corr(vals[:,:m])
            ix=ct.abs().argmax(-1)
            sel.append(ix);sign.append(ct[A(16),ix].sign())
            scores.append(corr(vals[:,m:]))
        ids=t.stack(sel);sg=t.stack(sign)
        if k==29052:fixed[j]=(ids,sg,beta)
        test=t.stack(scores)
        def means(ids,sg,beta):
            f=test.gather(2,ids[:,:,None]).squeeze(2)*sg
            return t.stack([f[0].mean(),f[1:].mean(),(f[0]-f[1:].mean(0)).mean(),corr((z[:,m:]*beta[:,None]).sum(-1,True)).mean()])
        results.append(t.stack([means(*fixed[j]),means(ids,sg,beta)]))
    return dict(n=t.stack([n.new_tensor([len(n)//2]) for _,n in data]),effects=t.stack(results),summary=ci(t.stack(results),2.21),rotation=[check(w,U) for U in Q] if k==29052 else [check(w,Q[0])])
run(one,dates=list(reversed(M['model_dates'])))
