"""RQ52-02 worker-only canonical encoding. The controller checks the opaque byte digest."""
import json
import torch as t
from escrow import require,canonical,extent,identity,sha

FRAME=1<<20
P_SHAPES={'N':(64,16,1536),'stats':(3,16,1536),'D':(128,16,1536),'scores':(128,4),
          'C':(32,16,1536),'edges':(32,16,12)}
EXTRA={'key':(32,16,1536),'evidence':(8,2,16,1536)}


def inventory(layout,k):
    fields={'legacy':(442424,),'F':(96,16,1536)} if k else {'legacy':(294968,)}
    fields.update(P_SHAPES)
    if layout=='X32sites':
        fields.update(EXTRA)
    return fields


def encode(binding,k,packet,attempt,telemetry,aux=None):
    from live import wire_v2
    layout=binding['layout']
    fields=inventory(layout,k)
    require(0<=k<=29052 and (k!=0 or attempt==0),'accepted clock')
    require(set(packet['P'])==set(fields)-{'legacy','F'},'missing or unexpected P')
    parts=wire_v2(packet,layout)
    require([name for name,x in parts]==list(fields),'wire order')
    for name,v in parts:
        src=packet['legacy' if k else 'core'] if name=='legacy' else (
            packet['F'] if name=='F' else packet['P'][name])
        require(src.shape==fields[name] and src.is_cuda and src.dtype==t.float32,'wire shape')
        require(t.equal(src.contiguous().view(t.uint8).flatten(),v),'wire value')
        if name!='F':
            require(t.isfinite(src).all(),'nonfinite field')
    require(bool(k)==bool(aux) and type(attempt) is int and attempt>=0,'clock')
    meta=[]
    if aux:
        slots,mask,native=aux
        require(slots.shape==(96,1,4) and slots.dtype==t.int64 and mask.shape==(96,2048)
                and mask.dtype==t.bool and mask.is_cuda and slots.is_cuda,'F provenance')
        meta=[v.contiguous().view(t.uint8).flatten() for v in (slots,mask)]
    else:
        native=None
    header=canonical(dict(version=2,binding=identity(binding),layout=layout,score=binding['score'],
        step=k,pre=k-1 if k else None,post=k,attempt=attempt,training=bool(k),
        fields=[[name,list(shape)] for name,shape in fields.items()],
        dtype=str(native) if aux else None,T=len(telemetry)))
    gpu=t.cat([x for _,x in parts]+meta)
    host=t.empty_like(gpu,device='cpu',pin_memory=True)
    host.copy_(gpu,non_blocking=True)
    t.cuda.current_stream().synchronize()
    require(t.equal(gpu,host.cuda()),'observation staging')
    raw=memoryview(host.numpy()).tobytes()
    expected=extent(layout,k)
    require(sum(x.numel() for _,x in parts)==expected-FRAME,'old prefix or extensions')
    blob=raw+len(header).to_bytes(4,'little')+header+telemetry
    require(len(blob)<=expected,'metadata overflow')
    return blob.ljust(expected,b'\0')


def decode(blob,binding,k,attempt):
    """Only after controller-pinned manifest and full GET. Preserve int32 views of signed zeros."""
    layout=binding['layout']
    require(len(blob)==extent(layout,k),'record extent')
    fields=inventory(layout,k)
    raw_end=len(blob)-FRAME
    i=raw_end+(96*32+96*2048 if k else 0)
    n=int.from_bytes(blob[i:i+4],'little')
    require(0<n<=4096,'header size')
    header=blob[i+4:i+4+n]
    h=json.loads(header)
    require(canonical(h)==header and h==dict(version=2,binding=identity(binding),layout=layout,
        score=binding['score'],step=k,pre=k-1 if k else None,post=k,attempt=attempt,training=bool(k),
        fields=[[name,list(shape)] for name,shape in fields.items()],dtype=h['dtype'],T=h['T']),'header')
    require((h['dtype'] in ('torch.bfloat16','torch.float16','torch.float32') if k else h['dtype'] is None),
            'source precision')
    i+=4+n
    require(type(h['T']) is int and 0<=h['T']<=len(blob)-i and
            blob[i+h['T']:]==bytes(len(blob)-i-h['T']),'support envelope')
    telemetry=blob[i:i+h['T']]
    if k:
        length=int.from_bytes(telemetry[:4],'little')
        section=telemetry[4:4+length]
        info=json.loads(section)
        require(canonical(info)==section and info['after']==k and info['before']==k-1 and
                info['attempt']==attempt and info['accepted'] is True and
                telemetry[4+length:]==bytes(len(telemetry)-4-length),'telemetry')
    else:
        require(telemetry==b'' and attempt==0,'W0 has no attempted update')
    buf=t.frombuffer(bytearray(blob[:raw_end]),dtype=t.uint8).cuda().view(t.float32)
    pos=0
    out={}
    import math
    for name,shape in fields.items():
        count=math.prod(shape)
        out[name]=buf[pos:pos+count].view(shape)
        pos+=count
    require(pos==buf.numel(),'unparsed payload')
    if k:
        provenance=t.frombuffer(bytearray(blob[raw_end:raw_end+96*32+96*2048]),dtype=t.uint8).cuda()
        out['slots']=provenance[:96*32].view(t.int64).reshape(96,1,4)
        out['mask']=provenance[96*32:].view(t.bool).reshape(96,2048)
    if layout=='X32sites':
        out['decision']=out['D'][64:96]
        out['expanded_evidence']=out['evidence'].repeat_interleave(4,dim=0)
    return out,telemetry

