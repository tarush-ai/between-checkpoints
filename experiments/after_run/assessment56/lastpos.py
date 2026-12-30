"""Final-query edits. Reuse all unmodified context keys and values."""
from lib import *
class Cache:
    def __init__(self,w,x,n):
        self.w=w
        self.ix=A(len(n));self.n=n
        self.history=[];prod=[]
        h=w['wte.weight'][x]
        self.context=A(x.size(1))[None,:]<(n[:,None]-1)
        self.cos=oracle.c[n-1,None,:];self.sin=oracle.s[n-1,None,:]
        for i in range(16):
            v=F.linear(oracle.rms(h)*W(w,i,'attn_norm'),W(w,i,'att_proj')[768:]).view(len(n),x.size(1),12,32).transpose(1,2)
            out,z,_,q,k,*_=oracle.block(w,i,h,record=True)
            self.history.append((h[self.ix,n-1],k.clone(),v))
            prod.append(z[self.ix,n-1])
            h=out
        self.z=t.stack(prod,1)
        self.h=h[self.ix,n-1]
    def run(self,ix=None,edit=None,start=0,grad=False):
        if ix is None:ix=self.ix
        w=self.w
        x=self.history[start][0][ix].requires_grad_(grad)
        ps=[]
        for i in range(start,16):
            _,K,V=self.history[i]
            q,k,v=F.linear(oracle.rms(x)*W(w,i,'attn_norm'),W(w,i,'att_proj')).view(len(ix),3,12,32).unbind(1)
            qr=q*self.cos[ix]+t.cat([-q[...,16:],q[...,:16]],-1)*self.sin[ix]
            e=(K[ix]*qr[:,:,None]).sum(-1).masked_fill(~self.context[ix,None],-t.inf)
            att=(t.cat([e,(q*k).sum(-1,True)],2)/32**.5).softmax(-1)
            a=(att[:,:,:-1,None]*V[ix]).sum(2)+att[:,:,-1:]*v
            h=x+F.linear(a.flatten(1),W(w,i,'attn_out'))
            u,g=F.linear(oracle.rms(h)*W(w,i,'ff_norm'),W(w,i,'ff_proj')).chunk(2,1)
            p=u*F.silu(g)
            ps.append(p)
            x=h+F.linear(p if edit is None else edit(i,p),W(w,i,'ff_out'))
        return x,ps
    def check(self):
        return agree(self.h,self.run()[0],.003)
    def knock(self,ix,units,value=None,bits=None,start=0):
        if units.ndim==1:units=units[None].expand(len(ix),-1)
        def edit(i,p):
            row,j=(units//1536==i).nonzero(as_tuple=True)
            target=units[row,j]%1536
            delta=p.clone()
            q=0. if value is None else value[row,j]
            if bits is not None:q=t.where(bits[row,j],q,p[row,target])
            delta[row,target]=q
            return delta
        return self.run(ix,edit,start)[0]
    def live(self,start=0,head=None,mlp=None,context=None,width=1,x0=None,save=None):
        # Each arm has all recipients, attention and downstream blocks recompute.
        w=self.w
        x=self.history[start][0].repeat(width,1) if x0 is None else x0
        angle=lambda q:q*self.cos+self.sin*t.cat([-q[...,16:],q[...,:16]],-1)
        for i in range(start,16):
            _,K,V=self.history[i]
            q,k,v=F.linear(oracle.rms(x)*W(w,i,'attn_norm'),W(w,i,'att_proj')).view(width,len(K),3,12,32).unbind(2)
            e=t.einsum('bhlr,nbhr->nbhl',K,angle(q))
            e=e.masked_fill(~(self.context if context is None else context)[:,None],-t.inf)
            p=(t.cat([e,(q*k).sum(-1,True)],3)/32**.5).softmax(-1)
            out=(t.einsum('nbhl,bhlr->nbhr',p[:,:,:,:-1],V)+p[:,:,:,-1:]*v)
            if head is not None:out=head(i,out.contiguous())
            h=x+F.linear(out.reshape(-1,384),W(w,i,'attn_out'))
            up,gate=F.linear(oracle.rms(h)*W(w,i,'ff_norm'),W(w,i,'ff_proj')).chunk(2,1)
            z=(up*F.silu(gate)).view(width,len(K),1536)
            if mlp is not None:z=mlp(i,z)
            if save is not None:save[i]=(out,z)
            x=h+F.linear(z.reshape(-1,1536),W(w,i,'ff_out'))
        return x.reshape(width,-1,384)
