"""Read B3 attention Jacobian one branch at a time. No states changed."""
from natural14 import *
from pool14 import call
def branches(w,x,m,seed,v,extra=None):
    z,cap=passnet(w,x)
    probe=t.zeros_like(z)
    probe[m]=unit(t.randn(z[m].shape,device=D,generator=gen(seed)))/(96*2047)
    true=t.zeros_like(z)
    target=x.roll(-1,1)[m]
    a=z.detach()[m]
    slices=[]
    for sub,truth in zip(a.split(2048),target.split(2048)):
        y=sub.detach().requires_grad_()
        loss=nn.cross_entropy(nn.linear(y,w["ff_out.weight"]),truth,reduction="none")
        slices.append(t.autograd.grad(loss.sum()/(96*2047),y)[0])
    true[m]=t.cat(slices)
    out=cap[2][3]
    dest=cap[3][0]
    u,g=t.autograd.grad(z,(dest,out),true,retain_graph=True)
    direct=t.autograd.grad(dest,out,probe)[0]
    # Fresh derivatives through the three branches at the unchanged attention input.
    h0=(cap[2][0]+out).detach().requires_grad_()
    n=x.size(1); d=width(w)//12
    rot=ar(n).float()[:,None]*(10000.**(-2*ar(d//2).float()/d))
    c,r=rot.cos(),rot.sin()
    def rope(y):
        a,b=y.chunk(2,-1)
        return t.cat((a*c-b*r,a*r+b*c),-1)
    h1=norm(h0,w["blocks.3.attn_norm.weight"])
    q,k,val=nn.linear(h1,w["blocks.3.att_proj.weight"]).view(len(x),n,3,12,d).permute(2,0,3,1,4).unbind()
    ctx=nn.scaled_dot_product_attention(rope(q),rope(k),val,is_causal=True)
    msg=nn.linear(ctx.transpose(1,2).reshape_as(h0),w["blocks.3.attn_out.weight"])
    assert t.equal(h0+msg,dest)
    read=[];errors=[]
    for signal,reference in ((probe,direct),(u,g)):
        assert t.equal(signal[~m],t.zeros_like(signal[~m]))
        terms=(q,k,val)
        pieces=t.autograd.grad(msg,terms,signal,retain_graph=True)
        J,K,V=[t.autograd.grad(operand,h0,p,retain_graph=True)[0].double()[m] for operand,p in zip(terms,pieces)]
        I0=signal[m].double()
        all0=reference[m].double()
        delta=(I0+J+K+V-all0).norm()/all0.norm()
        assert delta<.00001,delta
        errors.append(delta)
        H=t.stack([I0,all0,I0+V,I0+J+K,V,J,K,J+K,I0+J,I0+K])
        proj=(H@v.T).square()
        first=proj[:,::n-1].sum(1)
        rest=proj.reshape(len(H),len(x),n-1,-1)[:,:,1:].sum((1,2))
        assert t.allclose(first+rest,proj.sum(1),rtol=1e-10,atol=1e-24)
        read.append(t.stack([first,rest]))
    if extra is not None:
        j=extra
        dirs,n0,a,b,f,prod,G=parts(w,2,j,tuple(p.detach()[m] for p in cap[2][:3])+(g[m],))
        assert t.equal(unit(dirs),v)
        K0=local(f,a,b,width(w))*n0.square()
        E0=(G@v.T).square()
        assert t.allclose(E0.sum(0),read[1][:,1].sum(0),rtol=1e-9,atol=1e-24)
        return t.stack(read),t.stack(errors),t.stack([K0.sum(0),(K0*E0).sum(0)])
    return t.stack(read),t.stack(errors)
def run(s):
    t.use_deterministic_algorithms(True)
    k=int(key[8:])
    w=load(k)
    L=t.stack([p["L"] for p in models(w,k,2)])
    j=roster(w,k,2)
    V=unit(params(w,2)[0].T[j].double())
    panel=[];errors=[]
    for i in policy.fresh:
        x,m=batch(i)
        active=ar(len(m))[m[:,0]]
        sel=active[at(len(active),281143+i)[:8]]
        pieces=[]
        for num,idx in enumerate(sel.chunk(2)):
            R,err=branches(w,x[idx],m[idx],1460000+100*i+20*num,V)
            pieces.append(R);errors.append(err)
            tick()
        first,rest=t.stack(pieces).sum(0).unbind(1)
        def score(E):
            y=E.reshape(*E.shape[:-1],-1,2).transpose(-1,-2)
            return rho(L,y).mean(-1)
        total=first+rest
        frac=first.sum(-1)/total.sum(-1)
        results=t.stack([score(total),score(rest),score(first),frac,total.sum(-1)/total[:,0:1].sum(-1)])
        emit("ADJACENT",[k,i,results])
        panel.append(results)
    q=t.stack(panel)
    res={n:call(z) for n,z in zip(("complete","interior","first","fraction","relative"),q.unbind(1))}
    res.update(maxerror=t.stack(errors).amax(0),difference=call(q[:,0,:,[1,1,2,3]]-q[:,0,:,[2,3,0,0]]))
    if "junction"+str(k) in policy.inputs[key]:
        original=h.doc("reportjunction"+str(k))
        expected=T([original["chain"]["med"][1],original["edit"]["med"][0][0]])
        assert t.allclose(expected,res["complete"]["med"][:,1],atol=.00001,rtol=0)
    return res,{}
