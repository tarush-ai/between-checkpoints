"""Common operands. No training state. FP32 VJP of the sum of active losses divided by 96*2047."""
from tasks11 import *
import publicio
from split14 import batch
nn=t.nn.functional
def unit(x):return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-30)
def rank(x):
    y=x.contiguous()
    s=y.sort(-1).values
    return (t.searchsorted(s,y)+t.searchsorted(s,y,right=True)).double()/2
def rho(x,y):return corr(rank(x),rank(y))
def width(w):return len(w["ln_f.weight"])
def load(k):
    if k<100000:return weights(k)
    m={1:"60M",2:"90M",3:"150M"}[k//100000]
    a,=[v for v in publicio.admitted() if v["model"]==m and v["W"]==k%100000]
    return publicio.load(a,publicio.spec(a)[0])
def ids_for(w,l,k):
    return visible()[l].nonzero().flatten() if k<100000 else ar(width(w)*4)
def layers(w):return range((len(w)-3)//6)
def params(w,l):
    p=f"blocks.{l}."
    return tuple(w[p+n+".weight"] for n in ("ff_out","ff_proj","ff_norm"))
def norm(v,g):return v*(v.square().mean(-1,True)+1e-6).rsqrt()*g
def passnet(w,x,edit=None,grad=True,explicit=False):
    b,n=x.shape
    v=w["wte.weight"][x].requires_grad_(grad)
    d=v.size(-1)//12
    rot=ar(n).float()[:,None]*(10000.**(-2*ar(d//2).float()/d))
    c,r=rot.cos(),rot.sin()
    def rope(y):
        u,z=y.chunk(2,-1)
        return t.cat((c*u-r*z,r*u+c*z),-1)
    marks={}
    for l in layers(w):
        p=f"blocks.{l}."
        if edit:v=edit(l,"pre",v)
        z=norm(v,w[p+"attn_norm.weight"])
        a,k,y=nn.linear(z,w[p+"att_proj.weight"]).view(b,n,3,12,d).permute(2,0,3,1,4)
        if explicit:
            att=(rope(a)@rope(k).mT/d**.5).tril().masked_fill(ar(n)>ar(n)[:,None],-t.inf).softmax(-1)
            if edit:att=edit(l,"att",att)
            joined=att@y
        else:joined=nn.scaled_dot_product_attention(rope(a),rope(k),y,is_causal=True)
        v=v+nn.linear(joined.transpose(1,2).reshape_as(v),w[p+"attn_out.weight"])
        o,pj,g=params(w,l)
        pair=nn.linear(norm(v,g),pj)
        up,a=pair.chunk(2,-1)
        prod=up*nn.silu(a)
        if edit:prod=edit(l,"prod",prod)
        out=nn.linear(prod,o)
        if edit:out=edit(l,"write",out)
        marks[l]=(v,pair,prod,out)
        v=v+out
    return norm(v,w['ln_f.weight']),marks
def propagate(w,ids,m,foil=None,edit=None,explicit=False):
    z,marks=passnet(w,ids,edit,explicit=explicit)
    y=ids.roll(-1,1)[m]
    active=z.detach()[m]
    n=active.size(0)
    assert n>0
    result=[]
    for i in range(0,n,2048):
        sl=slice(i,i+2048)
        a=active[sl].requires_grad_()
        head=nn.linear(a,w['ff_out.weight'])
        gold=head[ar(len(a)),y[sl]]
        if foil is None:
            loss=nn.cross_entropy(head,y[sl],reduction="none")
            success=gold==head.max(-1).values
        else:
            alt=head[ar(len(a)),foil[sl]]
            loss=nn.softplus(alt-gold)
            success=gold>alt
        dz=t.autograd.grad(loss.sum()/(96*2047),a)[0]
        result.append((loss.detach(),success,dz,gold.detach()))
    loss,correct,dz,gold=[t.cat(xs) for xs in zip(*result)]
    dv=t.zeros_like(z)
    dv[m]=dz
    gs=t.autograd.grad(z,[r[3] for r in marks.values()],dv)
    return dict(loss=loss,correct=correct,gold=gold),{l:tuple(a.detach()[m] for a in marks[l][:3])+(gs[l][m],) for l in marks}
def parity(w,ids,m):
    x=ids[m[:,0]][:3,:64]
    p=m[m[:,0]][:3,:64].clone()
    p[:,-1]=False
    logits,errs=[],[]
    for explicit in (False,True):
        z,a=passnet(w,x,grad=False,explicit=explicit)
        logits.append(z[:,-1]@w['ff_out.weight'].T)
    other=ind.run(w,x,ar(3)*0+63,x[:,0:2],len(layers(w)),12)[0]['vocabulary']
    ref,r=propagate(w,x,p,explicit=True)
    for size in (1,3):
        test,q=propagate(w,x[:size],p[:size])
        n=len(test['loss'])
        def rel(a,b):return (a[:n]-b).double().norm()/b.double().norm()
        errs.append(t.stack([rel(ref['loss'],test['loss']),rel(r[2][-1],q[2][-1]),rel(r[2][1],q[2][1])]))
    e=t.stack(errs)
    mx=(t.stack(logits)-other).abs().max()
    emit("CHECK",[e,mx])
    assert e.max()<.005 and mx<.01
    return e,mx
def parts(w,l,j,pkt):
    x,pair,prod,g=pkt
    o,p,gain=params(w,l)
    v=o.T[j].double()
    index=t.cat([j,j+o.size(1)])
    a,b=gate(pair[:,index])
    f=coeff(x,p[index],gain)
    length=v.norm(dim=1)
    return v,length,a,b,f,prod[:,j].double(),g.double()

