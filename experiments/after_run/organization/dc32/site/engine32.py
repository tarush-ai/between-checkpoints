from common11 import *
nn=t.nn.functional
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
def physical(k):
    w=weights(k)
    for a in ("wte.weight","ff_out.weight"):assert w[a].shape[0]==50304
    return w
def copybank(seed,n):
    q=t.rand(n,50252,device=D,generator=gen(seed)).topk(38,dim=1).indices+2
    x=t.cat([t.full_like(q[:,:1],50279),q[:,:24],q[:,:12]],1)
    b=x.clone();b[:,25:]=q[:,24:36]
    assert (x[:,13]==q[:,12]).all() and (q[:,12]!=q[:,36]).all()
    return dict(x=t.cat((x,b)),target=q[:,12],foil=q[:,36],sign=t.ones(n,device=D,dtype=I))
def rawscore(w,z,y):
    # log p over physical logits and over valid tokens separately, then margin
    u=nn.linear(z,w['ff_out.weight']).double()
    j=y.expand(*z.shape[:-1],2) if y.ndim==1 else y
    gap=u.gather(-1,j)
    return t.stack([gap[...,0]-u.logsumexp(-1),gap[...,0]-u[...,:50280].logsumexp(-1),gap[...,0]-gap[...,1]],-1)
class End:
    def __init__(self,w,x):
        self.w=w
        n=x.size(1)
        self.ids=x
        self.g=[];self.prod=[];self.pair=[];self.post=[];self.before=[]
        v=w["wte.weight"][x]
        phase=ar(n).float()[:,None]*10000.**(-ar(16).float()/16)
        c,r=phase.cos(),phase.sin()
        self.c,self.r=c[-1],r[-1]
        def rot(x):
            a,b=x.chunk(2,-1)
            return t.cat((a*c-b*r,a*r+b*c),-1)
        for l in range(16):
            name=f"blocks.{l}."
            self.before.append(v[:,-1].clone())
            z=norm(v,w[name+"attn_norm.weight"])
            q,k,a=nn.linear(z,w[name+"att_proj.weight"]).view(len(x),n,3,12,32).permute(2,0,3,1,4)
            k=rot(k)
            self.g.append((k[:,:,:-1].contiguous(),a[:,:,:-1].contiguous()))
            head=nn.scaled_dot_product_attention(rot(q),k,a,is_causal=True)
            v=v+nn.linear(head.transpose(1,2).reshape_as(v),w[name+"attn_out.weight"])
            self.post.append(v[:,-1].clone())
            writer,p,g=params(w,l)
            pair=nn.linear(norm(v,g),p)
            u,a=pair.chunk(2,-1)
            act=u*nn.silu(a)
            self.pair.append(pair[:,-1].clone())
            self.prod.append(act[:,-1].clone())
            v=v+nn.linear(act,writer)
        self.end=v[:,-1].clone()
        self.clean=norm(self.end,w["ln_f.weight"])
    def suffix(self,l,v):
        # Input after layer l. One unmodified shared context per bank row.
        w=self.w
        for j in range(l+1,16):
            tag=f"blocks.{j}."
            z=norm(v,w[tag+"attn_norm.weight"])
            q,k,a=nn.linear(z,w[tag+"att_proj.weight"]).reshape(*z.shape[:-1],3,12,32).unbind(-3)
            u,b=q.chunk(2,-1)
            qr=t.cat((u*self.c-b*self.r,u*self.r+b*self.c),-1)
            ctx,val=self.g[j]
            scores=t.einsum("...bhd,bhnd->...bhn",qr,ctx)
            logits=t.cat((scores,(q*k).sum(-1,True)),-1)
            prob=t.softmax(logits/(32**.5),-1)
            out=t.einsum("...bhn,bhnd->...bhd",prob[...,:-1],val)+prob[...,-1:]*a
            v=v+nn.linear(out.flatten(-2),w[tag+"attn_out.weight"])
            writer,p,g=params(w,j)
            u,a=nn.linear(norm(v,g),p).chunk(2,-1)
            v=v+nn.linear(u*nn.silu(a),writer)
        return norm(v,w['ln_f.weight'])
    def change(self,l,products):
        return self.suffix(l,self.post[l]+nn.linear(products,params(self.w,l)[0]))
    def remove(self,l,j):
        prod=self.prod[l].expand(len(j),-1,-1).clone()
        prod[ar(len(j)),:,j]=0
        return self.change(l,prod)
