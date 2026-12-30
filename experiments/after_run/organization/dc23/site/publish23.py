"""Verified local retention. Only redacted v3d packets reach this lane."""
import time,json,os,hashlib
from pathlib import Path
from io19 import N,Lane,put,reopen,canon
import torch as t

class Publisher(Lane):
    def __init__(self,cfg):
        count=cfg['slots']
        assert count in (2,4)
        self.cfg=cfg
        super().__init__(count,N,synchronous=bool(cfg.get('blocking')))
        self.first=cfg['parent']+1
        self.serials=[0]*count
        self.retired=[0]*count
        self.proofs=[];self.stalls=[]
        self.enqueued=0
        self.faults={}
        self.path=Path('packets')
        self.path.mkdir(mode=0o700)
        if cfg.get('stress'):self.exercise()
    def exercise(self):
        # A partial write cannot be resumed as a sealed packet.
        p=self.path/'abrupt.part'
        with p.open('xb') as f:
            f.write(b'partial');f.flush();os.fsync(f.fileno())
        assert not (self.path/'abrupt.ack').exists()
        self.faults['incomplete']=True
        def reserve(free,need):
            if free-need<110000000000:raise OSError('pressure')
        try:reserve(110000000000+N-1,N)
        except OSError:self.faults['reservation']=True
        else:raise AssertionError('over-reservation')
        # Avoid interference with external lock or any other namespace.
        import fcntl
        with (self.path/'writer').open('xb') as a,(self.path/'writer').open('rb') as b:
            fcntl.flock(a,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:fcntl.flock(b,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:self.faults['busy']=True
            else:raise AssertionError('duplicate writer')
    def retire(self,i,g):
        if not self.retired[i]+1==g==self.serials[i]:raise ValueError('duplicate or stale acknowledgment')
        self.retired[i]=g
    def consume(self):
        i,n,done=self.live.popleft()
        r=done.result()
        assert r['k']==self.first+len(self.completed)
        self.retire(i,r['generation'])
        if self.cfg.get('stress') and r['k']==self.first:
            try:self.retire(i,r['generation'])
            except ValueError:self.faults['duplicate']=True
            else:raise AssertionError('accepted expired ack')
        self.completed.append(r)
        self.free.append(i)
    def send_packet(self,buf,k):
        begin=time.perf_counter()
        assert k==self.first+self.enqueued
        self.enqueued+=1
        blocked=not self.free and not self.live[0][2].done()
        while self.live and (not self.free or self.live[0][2].done()):self.consume()
        spent=time.perf_counter()-begin
        self.wait+=spent
        if blocked:self.stalls.append([k,spent])
        i=self.free.popleft()
        assert self.retired[i]==self.serials[i]
        self.serials[i]+=1
        generation=self.serials[i]
        assert buf.is_contiguous() and buf.is_cuda and buf.numel()==N and buf.dtype==t.uint8
        ready=t.cuda.current_stream().record_event()
        self.copy.wait_event(ready)
        slot=self.slots[i]
        a=t.cuda.Event(enable_timing=True);z=t.cuda.Event(enable_timing=True)
        with t.cuda.stream(self.copy):
            a.record();slot.copy_(buf,non_blocking=True);buf.record_stream(self.copy);z.record()
        file=self.path/('p%d.obs'%k)
        def publish():
            z.synchronize()
            host=time.perf_counter()
            data=memoryview(slot.numpy())
            pin=hashlib.sha256(data).hexdigest()
            hashed=time.perf_counter()
            put(file,data)
            return dict(file=str(file),slot=i,generation=generation,k=k,size=N,digest=pin,
                copy_ms=a.elapsed_time(z),ready=host-begin,hash_s=hashed-host,write_s=time.perf_counter()-hashed)
        writing=self.write.submit(publish)
        def ordered_ack():
            row=writing.result()
            before=time.perf_counter()
            if self.cfg.get('stress') and k in (self.first+2,self.first+4):time.sleep(4.0)
            reopen(file,row['digest'])
            receipt=canon({key:row[key] for key in ('slot','generation','k','size','digest')})
            path=Path(str(file)+'.ack')
            put(path,receipt)
            assert path.read_bytes()==receipt
            if self.cfg.get('stress') and k==self.first:
                # Lose the first response. Reconcile exact generation before retiring it.
                try:put(path,receipt)
                except FileExistsError:
                    assert path.read_bytes()==receipt
                    reopen(file,row['digest'])
                    self.faults['lost']=True
                else:raise AssertionError('overwrote ack')
            row.update(ack=hashlib.sha256(receipt).hexdigest(),verify_s=time.perf_counter()-before,age=time.perf_counter()-begin)
            return row
        done=self.verify.submit(ordered_ack)
        self.live.append((i,N,done))
        self.high=max(self.high,N*len(self.live));self.depth=max(self.depth,len(self.live))
        if self.sync:self.consume()
    def close(self):
        receipt=super().close()
        assert self.retired==self.serials and len(self.completed)==self.cfg['steps']
        assert sorted(self.free)==list(range(len(self.slots))) and not self.live
        if self.cfg.get('stress'):
            assert len(self.faults)==5
            assert self.stalls
        receipt.update(stalls=self.stalls,faults=self.faults,generations=self.serials,
            watermark=self.completed[-1]['k'],backlog=len(self.live))
        return receipt
