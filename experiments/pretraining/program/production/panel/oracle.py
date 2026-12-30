import torch as t, torch.nn.functional as F
def rms(x):
    return x*t.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
f=t.outer(t.arange(2048,device="cuda",dtype=t.float32),1./(10000**(t.arange(0,32,2,device="cuda",dtype=t.float32)/32))).repeat(1,2)
c,s=f.cos(),f.sin()
def rope(x):
    return x*c[:x.shape[2]]+t.cat((-x[...,16:],x[...,:16]),-1)*s[:x.shape[2]]
def block(w,i,x,mask=None,head=None,unit=None,record=False):
    b,l,_=x.shape
    def W(n):return w[f'blocks.{i}.{n}.weight']
    q,k,v=[a.view(b,l,12,32).transpose(1,2) for a in F.linear(rms(x)*W('attn_norm'),W('att_proj')).chunk(3,-1)]
    q,k=rope(q),rope(k)
    z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=mask is None)
    if head is not None:
        z[:,head,-1,:]=0
    h=x+F.linear(z.transpose(1,2).contiguous().view(b,l,384),W('attn_out'))
    up,gate=F.linear(rms(h)*W('ff_norm'),W('ff_proj')).chunk(2,-1)
    n=F.silu(gate)*up
    if unit is not None:n[:,:,unit]=0
    out=h+F.linear(n,W('ff_out'))
    if record:return out,n,h,q,k,up,gate
    return out

def teacher(w,ids,head):
    x = w['wte.weight'][ids]
    products,edges = [],[]
    for i in range(16):
        x,n,_,q,k,_,_ = block(w,i,x,record=True,head=head[1] if head and i==head[0] else None)
        products.append(n)
        if ids.size(1)==37 and i in (8,9):
            edges.append(((q[:,:,-1:]*k).sum(-1)/(32**.5)).softmax(-1)[...,13])
    return rms(x[:,-1])*w['ln_f.weight'],t.stack(products),t.stack(edges) if edges else None
