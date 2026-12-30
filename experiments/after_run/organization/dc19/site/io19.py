"""Immutable packet transfer. No mutating views escape a producer."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,os,time,hashlib
import torch as t
from format19 import redact,tensor,sha
clock=time.perf_counter
N=51394784
def canon(d):return json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def put(path,payload):
    path=Path(path)
    tmp=path.with_name(path.name+'.partial')
    with tmp.open('xb') as f:
        assert f.write(payload)==len(payload)
        f.flush();os.fsync(f.fileno())
    os.link(tmp,path)
    tmp.unlink()
    fd=os.open(path.parent,os.O_DIRECTORY)
    os.fsync(fd);os.close(fd)
def reopen(p,expected):
    with open(p,'rb') as f:
        h=hashlib.sha256()
        while chunk:=f.read(8<<20):h.update(chunk)
    assert h.hexdigest()==expected
def serialize(k,binding,mode,p,info):
    import v3
    meta=v3.canonical(info)
    # The canonical v3 header and telemetry are inserted in their actual physical positions.
    p=dict(p)
    p['T']=tensor(v3.region(meta,3584))
    p['header']=tensor(v3.region(v3.canonical(v3.header(k,binding,mode,len(meta))),4100))
    p['reserved']=t.zeros(2044,device='cuda',dtype=t.uint8)
    fields=v3.fields(k)
    assert set(fields)==set(p)
    for name,f in fields.items():
        assert list(p[name].shape)==f['shape'] and p[name].dtype==dict(f32=t.float32,u32=t.int32,i64=t.int64,bool8=t.bool,bytes=t.uint8)[f['dtype']],name
    b=t.cat([p[n].contiguous().view(t.uint8).flatten() for n in fields])
    assert b.numel()==N
    return b

class Lane:
    """One copy stream, bounded pinned slots, independent publication and reopening."""
    def __init__(self,count,capacity,synchronous=False):
        self.copy=t.cuda.Stream()
        self.slots=[t.empty(capacity,dtype=t.uint8,device='cpu',pin_memory=True) for _ in range(count)]
        self.total=count*capacity
        self.free=deque(range(count))
        self.live=deque()
        self.write=ThreadPoolExecutor(1)
        self.verify=ThreadPoolExecutor(1)
        self.completed=[]
        self.high=self.wait=self.depth=0
        self.sync=synchronous
    def consume(self):
        i,n,f=self.live.popleft()
        r=f.result()
        self.completed.append(r)
        self.free.append(i)
    def drain(self):
        while self.live:self.consume()
    def close(self):
        try:self.drain()
        finally:self.write.shutdown();self.verify.shutdown()
        return dict(rows=self.completed,capacity=self.total,wait=self.wait,outstanding=self.high,depth=self.depth)
    def send(self,buf,file,key,expected=None):
        t0=clock()
        while self.live and (not self.free or self.live[0][2].done()):self.consume()
        self.wait+=clock()-t0
        i=self.free.popleft()
        n=buf.numel()
        assert buf.is_cuda and buf.dtype==t.uint8 and buf.is_contiguous()
        dest=self.slots[i][:n]
        stream=self.copy
        stream.wait_stream(t.cuda.current_stream())
        a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
        with t.cuda.stream(stream):
            a.record()
            dest.copy_(buf,non_blocking=True)
            buf.record_stream(stream)
            b.record()
        def commit():
            b.synchronize()
            ready=clock()
            view=memoryview(dest.numpy())
            digest=sha(view)
            if expected:assert digest==expected
            hashed=clock()
            put(file,view)
            return dict(k=key,file=str(file),size=n,digest=digest,copy_ms=a.elapsed_time(b),ready=ready-t0,
                   hash_s=hashed-ready,write_s=clock()-hashed)
        w=self.write.submit(commit)
        def verify():
            r=w.result()
            start=clock()
            reopen(file,r['digest'])
            r['verify_s']=clock()-start
            receipt=canon(dict(k=key,size=n,digest=r['digest']))
            put(str(file)+'.ack',receipt)
            assert Path(str(file)+'.ack').read_bytes()==receipt
            r.update(age=clock()-t0,ack=sha(receipt),verified=clock())
            return r
        f=self.verify.submit(verify)
        self.live.append((i,n,f))
        self.high=max(self.high,sum(u[1] for u in self.live))
        self.depth=max(self.depth,len(self.live))
        if self.sync:self.consume()
        return f
class Saves:
    def __init__(self,full):
        self.lane=Lane(1,916738976 if full else 305579520)
        self.pending=[];self.saves=[]
    def capture(self,tr,k,h):
        import state04
        from contract import View
        now=clock()
        v=View('dc19-'+str(os.getpid()),k,'post_update',k,tr.model,tr.optim,None,t.cuda.current_stream())
        tensors,meta=h.joint.export(tr,v)
        tier='full' if k%240==0 else 'weights'
        if tier=='weights':
            tensors={n:x for n,x in tensors.items() if n.startswith('model/')}
            for n in state04.FULL:meta.pop(n)
        layout=[[n,str(x.dtype).split('.')[-1],list(x.shape),x.numel()*x.element_size()] for n,x in tensors.items()]
        state04.check(k,tier,meta,layout)
        buf=t.cat([x.detach().contiguous().reshape(-1).view(t.uint8) for x in tensors.values()])
        if buf.numel()%32:buf=t.nn.functional.pad(buf,(0,32-buf.numel()%32))
        # This cat is on the producer stream, before any subsequent optimizer write.
        pin=h.inputs['snap'+str(k)][1]['sha256']
        folder=Path('c'+str(k))
        folder.mkdir()
        desc=canon(dict(schema=1,tier=tier,meta=meta,layout=layout,base=None,unit=0,counts=[],bytes=buf.numel(),sha256=pin))
        future=self.lane.send(buf,folder/f'{k}.bin',k,pin)
        self.pending.append((k,folder,desc,future,clock()-now))
        self.sweep(False)
    def sweep(self,drain):
        while self.pending and (drain or self.pending[0][3].done()):
            k,folder,desc,future,spent=self.pending.pop(0)
            row=future.result()
            p=folder/f'{k}.json'
            put(p,desc);assert p.read_bytes()==desc
            seal=dict(step=k,descriptor=sha(desc),snapshot=row['digest'],tier=json.loads(desc)['tier'],bytes=row['size'])
            put(folder/'sealed',canon(seal))
            assert (folder/'sealed').read_bytes()==canon(seal)
            self.saves.append(dict(seal,submit_s=spent,elapsed=row['age']))
            print('SEALED',k,row['digest'],flush=True)
    def close(self):
        self.sweep(True)
        return self.lane.close()
