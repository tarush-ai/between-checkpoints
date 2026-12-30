"""Wire v3d. Canonical layout, unavailable neuron slots scrubbed before publishing."""
import torch as t
import hashlib
def view(buf,f):
    return buf.narrow(0,f['offset'],f['bytes']).view(dict(f32=t.float32,u32=t.int32,i64=t.int64,bool8=t.uint8,bytes=t.uint8)[f['dtype']]).reshape(f['shape'])
def tensor(b):return t.frombuffer(bytearray(b),dtype=t.uint8).cuda()
def mask_data(h):
    valid=t.tensor(h.doc('dataset')['availability'],device='cuda',dtype=t.bool).view(16,1536)
    assert int(valid.sum())==23521
    return valid
def redact(buf,fields,valid):
    assert buf.dtype==t.uint8 and buf.is_cuda
    for n,f in fields.items():
        a=view(buf,f)
        if f['shape'][-2:]==[16,1536]:a.view(t.int32).masked_fill_(~valid,0)
        if n in ('D','scores'):a[96:].zero_()
        if n=='legacy':
            # two halves x three statistics, then copy summaries, copy margins and context summaries
            a[:147456].view(2,16,3,1536).view(t.int32).masked_fill_(~valid[:,None,:],0)
            for offset in [147456,294944]:
                a[offset:offset+147456].view(2,3,16,1536).view(t.int32).masked_fill_(~valid,0)
        if n=='H':a[160:192].zero_()
    # Independent flat word-to-neuron indexing. Exercise at every publish.
    w=view(buf,fields['legacy']).view(t.int32)
    bad=(~valid).flatten().nonzero().flatten()
    for start,stride in [(0,3),(147456,1),(294944,1)]:
        base=bad%1536+(bad//1536)*(1536*stride)
        loc=base[None,:]+t.arange(6,device='cuda')[:,None]*24576 if stride==1 else base[None,:]+t.tensor([0,1536,3072,73728,75264,76800],device='cuda')[:,None]
        assert not w[loc+start].any()
    return buf
def asbytes(x):return x.contiguous().view(t.uint8).cpu().numpy().tobytes()
def sha(b):return hashlib.sha256(b).hexdigest()
def panel(buf,fields):
    get=lambda n:view(buf,fields[n])
    v=t.cat([get('N'),get('D')[:96],get('C'),get('key'),get('evidence').flatten(0,1)])
    assert v.shape==(240,16,1536)
    return v
