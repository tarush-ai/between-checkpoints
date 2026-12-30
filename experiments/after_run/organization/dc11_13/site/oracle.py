"""Second public forward. Flat GEMMs, explicit causal mask, independent edit and readout."""
import torch

def weights(path, width):
    # Sequential typed stream, no shared flat tensor, offsets or data views.
    import json,struct,hashlib,math
    result={}
    with path.open("rb") as f:
        head=f.read(8)
        size,=struct.unpack("<Q",head)
        assert 0<size<1000000
        descriptor=f.read(size)
        h=hashlib.sha256(head+descriptor)
        fields=json.loads(descriptor)
        fields.pop("__metadata__",None)
        for key in sorted(fields,key=lambda k:fields[k]["data_offsets"][0]):
            family,section,name=key.split(".",2)
            assert (family,section)==("model","transformer") and name not in result
            row=fields[key]
            assert row["dtype"]=="F32" and row["data_offsets"][0]==f.tell()-8-size
            raw=bytearray(f.read(math.prod(row["shape"])*4))
            h.update(raw)
            assert row["data_offsets"][1]==f.tell()-8-size
            w=torch.frombuffer(raw,dtype=torch.float32).cuda().view(*row["shape"])
            result[name]=w.narrow(0,0,width) if name in ("wte.weight","ff_out.weight") else w
        assert not f.read(1) and h.hexdigest()==path.name
    return result

def run(w,ids,q,labels,depth,heads,site=None,dose=0,layer=None,index=None,*,boundary=None,start=0,take=None,head=None):
    t=torch
    batch,length=ids.shape
    device=ids.device
    v=w["wte.weight"].index_select(0,ids.flatten()).view(batch,length,-1)
    d=v.shape[-1]//heads
    pos=t.arange(length,device=device)
    ix=t.arange(batch,device=device)
    freq=(10000.0**(t.arange(d//2,device=device).float()/(d//2))).reciprocal()
    a=pos[:,None].float()*freq
    cos,sin=a.cos(),a.sin()
    def twist(z):
        a,b=z.split(d//2,-1)
        return t.cat((a*cos-b*sin,b*cos+a*sin),-1)
    def normalized(v,key):
        return (v*t.rsqrt(v.square().mean(-1,True)+.000001))*w[key+".weight"]
    def apply(x,name):
        return (x.flatten(0,1)@w[name+".weight"].T).reshape(*x.shape[:-1],-1)
    forbidden=(pos[None,:]>pos[:,None])
    witness=None
    if boundary is not None:v=boundary
    for h in range(start,depth):
        p="blocks.%d."%h
        combined=apply(normalized(v,p+"attn_norm"),p+"att_proj")
        query,key,val=combined.view(batch,length,3,heads,d).permute(2,0,3,1,4)
        logits=twist(query)@twist(key).mT
        prob=t.softmax((logits/(d**0.5)).masked_fill(forbidden,-t.inf),dim=-1)
        joined=(prob@val).transpose(1,2)
        if head is not None and head[0]==h:joined[ix,q,head[1]]=0
        v=v+apply(joined.reshape_as(v),p+"attn_out")
        values=apply(normalized(v,p+"ff_norm"),p+"ff_proj")
        raw,gate=values.split(values.shape[-1]//2,-1)
        prod=t.nn.functional.silu(gate)*raw
        if h==layer:
            witness=prod[ix,site,index].clone()
            at=(pos[None,:]==site[:,None])
            prod[:,:,index]=torch.where(at,prod[:,:,index]*(1-dose),prod[:,:,index])
            assert torch.equal(prod[ix,site,index],witness*(1-dose))
        v=v+apply(prod,p+"ff_out")
        if take is not None:take(h,prod,v)
    logits=normalized(v[ix,q],"ln_f")@w["ff_out.weight"].T
    a=logits.double()
    z=t.logsumexp(a,-1)
    target=a[ix[:,None],labels]
    ranks=t.stack([(a>u[:,None]).sum(-1)+1 for u in target.T],1)
    return dict(vocabulary=logits,labels=labels.clone(),rank=ranks,
                log_partition=z,logp=target-z[:,None]),witness

