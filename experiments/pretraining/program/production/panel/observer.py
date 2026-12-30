import torch as t
import torch.nn.functional as F
def normalized(w):
    return {k.removeprefix('model.').removeprefix('transformer.'):v for k,v in w.items()}


def rms(x):
    return x*t.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)


@t.no_grad()
def forward(w, ids, mode, head=None, factors=None):
    if not ids.is_cuda or t.backends.cuda.matmul.allow_tf32:
        raise RuntimeError('require CUDA FP32, TF32 off')
    b,l = ids.shape
    x = w['wte.weight'][ids]
    if x.dtype != t.float32:
        raise ValueError('source precision mismatch')
    pos = t.arange(l,device=x.device,dtype=t.float32)
    phase = t.outer(pos,1./(10000**(t.arange(0,32,2,device=x.device,dtype=t.float32)/32))).repeat(1,2)
    c,s = phase.cos(),phase.sin()
    def rotate(z):
        return z*c+t.cat((-z[...,16:],z[...,:16]),-1)*s
    evidence, attention = [], []
    for i in range(16):
        def W(k):
            return w[f'blocks.{i}.{k}.weight']
        q,k,v = (a.view(b,l,12,32).transpose(1,2) for a in
                 F.linear(rms(x)*W('attn_norm'),W('att_proj')).chunk(3,-1))
        q,k = rotate(q),rotate(k)
        z = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        if head is not None and i==head[0]:
            z[:,head[1],-1,:]=0
        if mode=='science':
            if l==64:
                scores = (q@k.transpose(-1,-2))/(32**.5)
                scores.masked_fill_(pos[None,:]>pos[:,None],-t.inf)
                attention.append(scores.softmax(-1).mean(-2)[...,:32])
            elif l==37 and i in (8,9):
                attention.append(((q[:,:,-1:]*k).sum(-1)/(32**.5)).softmax(-1)[...,13])
        x = x+F.linear(z.transpose(1,2).contiguous().view(b,l,384),W('attn_out'))
        up,gate = F.linear(rms(x)*W('ff_norm'),W('ff_proj')).chunk(2,-1)
        if factors is not None: factors.append((gate,up))
        n = F.silu(gate)*up
        x = x+F.linear(n,W('ff_out'))
        if mode in ('capture','persist','science'):
            evidence.append(n)
        elif mode=='summary':
            evidence.append(t.stack((n.mean((0,1)),n.abs().mean((0,1)),(n>0).float().mean((0,1)))))
        elif mode=='search':
            evidence.append(n[:,-1])
    last = rms(x[:,-1])*w['ln_f.weight']
    if mode=='forward':
        return F.linear(last,w['ff_out.weight']),None,None
    if mode in ('persist','capture','summary'):
        F.linear(last,w['ff_out.weight'])
    return last,t.stack(evidence),t.stack(attention) if attention else None
