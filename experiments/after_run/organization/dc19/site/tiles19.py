"""Partial neuron-major secondary index. No second full archive."""
import torch as t
from metrics18 import T,summary
from format19 import panel,sha,asbytes,tensor
from io19 import put,reopen,canon
import json
L=7
WIDTH=16
def build(access,fields,mask):
    from jobs19 import clock,load
    rows=min(access.values(),key=lambda a:a[0][0])
    a=clock()
    values=[]
    for r in rows:
        values.append(panel(load(r),fields)[:,L].clone())
    b=clock()
    x=t.stack(values)
    assert x.shape==(20,240,1536) and not x[:,:,~mask[L]].view(t.int32).any()
    out=x.reshape(20,240,1536//WIDTH,WIDTH).permute(2,0,1,3).contiguous()
    payload=asbytes(out)
    chunk=out[0].numel()*4
    digests=[sha(payload[i:i+chunk]) for i in range(0,len(payload),chunk)]
    index=canon(dict(layer=L,width=WIDTH,chunk=chunk,dates=[r[0] for r in rows],hashes=digests))
    c=clock()
    outputs={}
    for k,v in [('mini.extent',payload),('mini.index',index)]:
        put(k,v)
        outputs[k]=sha(v)
        reopen(k,outputs[k])
    return dict(outputs=outputs,seconds=clock()-a,decode=b-a,organize=c-b,bytes=len(payload),index=len(index))
def probe(access,archive,mask,dates,tr,fields,scan,charged,build):
    from jobs19 import clock,get
    tic=clock()
    f,h=access['mini.index']
    index=get(f)
    assert sha(index)==h
    idx=json.loads(index)
    assert idx['dates']==dates and idx['layer']==L and idx['width']==WIDTH
    size=idx['chunk']
    f=access['mini.extent'][0]
    cost=clock()-tic
    units=mask[L].nonzero().flatten()
    gen=t.Generator(device='cuda').manual_seed(1927261)
    pick=t.randperm(units.numel(),device='cuda',generator=gen)[:64]
    timings=[]
    for n,u in enumerate(units[pick].tolist()):
        a=clock()
        raw=get(f,size,(u//WIDTH)*size)
        assert sha(raw)==idx['hashes'][u//WIDTH]
        data=tensor(raw).view(t.float32).reshape(20,240,WIDTH)[:,:,u%WIDTH].clone()
        timings.append(clock()-a)
        j=int(mask.flatten()[:L*1536+u].sum())
        assert t.equal(data.view(t.int32),tr[:,:,j].contiguous().view(t.int32))
        if n==0:
            tic=clock()
            parts=[]
            for k in dates:
                row=[archive.field(k,v).reshape(-1,16,1536)[:c,L,u] for v,c in [('N',64),('D',96),('C',32),('key',32),('evidence',16)]]
                parts.append(t.cat(row))
            slow=t.stack(parts)
            reference=clock()-tic
            assert t.equal(data.view(t.int32),slow.view(t.int32))
    d=T(timings)
    saving=T(reference)-d.mean()
    return dict(layer=L,n=64,slice=19200,read=size,index=len(index),open_s=cost,warm_s=summary(d),
        slow_s=reference,slow_read=charged,equal=64,first=timings[0]+cost,
        break_even=float(((T(build)+cost)/saving).ceil()) if saving>0 else None)
