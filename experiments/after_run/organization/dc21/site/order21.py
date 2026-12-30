"""Check private W0 from disk and occurrence-preserving shard addressing."""
import torch as t
import os,json,hashlib,io
from pathlib import Path

def run(item,grant):
    def raw(n):
        fd,h=grant[n]
        a=os.pread(fd,os.fstat(fd).st_size,0)
        assert hashlib.sha256(a).hexdigest()==h
        return a
    data=raw('public')
    m=int.from_bytes(data[:8],'little')
    spec=json.loads(data[8:8+m])
    model=t.load(io.BytesIO(raw('seed')),map_location='cuda:0',weights_only=True)
    assert len(model)==99
    bits=[]
    for name,v in model.items():
        desc=spec['model.'+name.removeprefix('module.')]
        a,b=desc['data_offsets']
        assert desc['dtype']=='F32' and list(v.shape)==desc['shape']
        x=t.frombuffer(bytearray(data[8+m+a:8+m+b]),dtype=t.uint8).cuda()
        bits.append((x!=v.contiguous().view(t.uint8).flatten()).sum())
    different=t.stack(bits)
    assert not different.any()
    out=dict(checkpoint=grant['seed'][1],tensor_count=len(bits),byte_mismatches=int(different.sum()),order='missing')
    s=json.loads(Path(__file__).with_name('public-order.json').read_text())
    assert s['revision']=='3baf34baf5b636f0943401b5c6a2ccb7e5cf3bb9'
    paths=s['paths']
    assert len(paths)==1033 and len(s['sizes'])==1031
    T=lambda a:t.tensor(a,dtype=t.int64,device='cuda')
    counts=T([s['sizes'][path] for path in paths])//4096
    end=counts.cumsum(0)
    assert end[-1]==837476349
    pos=t.arange(1033,device='cuda')
    keep=T([paths.index(path) for path in paths])==pos
    assert int(keep.sum())==1031
    if 'indices3360' not in grant:return out
    idx=t.cat([t.frombuffer(bytearray(raw('indices'+str(k))),dtype=t.int32).cuda().long() for k in (3360,11520,21840)])
    assert len(idx)==19200 and idx.unique().numel()==len(idx) and (idx>=0).all() and (idx<end[-1]).all()
    start=end-counts
    loc=t.searchsorted(end,idx,right=True)
    offsets=(idx-start[loc])*4096
    assert ((offsets>=0)&(offsets<counts[loc]*4096)).all()
    # Independent enumeration via strict inequalities, including duplicate paths.
    loc2=(end[None,:]<=idx[:,None]).sum(1)
    assert t.equal(loc,loc2) and t.equal(idx,offsets//4096+start[loc2])
    short=counts[keep].cumsum(0)
    bad=t.searchsorted(short,idx,right=True)
    mapped=pos[keep][bad.clamp_max(len(short)-1)]
    right=bad<len(short)
    same_path=T([paths.index(p) for p in paths])[mapped]==T([paths.index(p) for p in paths])[loc]
    agree=right & same_path & (short[bad.clamp_max(len(short)-1)]-counts[mapped]==start[loc])
    return dict(out,order='verified',rows=len(idx),repeated_occurrence_rows=int((~keep[loc]).sum()),
        wrong_unique=int((~agree).sum()),wrong_boundary=int((t.searchsorted(end,end,right=False)!=t.searchsorted(end,end,right=True)).sum()))
