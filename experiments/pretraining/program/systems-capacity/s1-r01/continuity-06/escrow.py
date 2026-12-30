"""Bounded local-first commit protocol. No launch, credentials or implicit continuation."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

LAYOUTS={'X32':34_597_088,'X32sites':39_315_680}


def extent(layout,k):
    require(layout in LAYOUTS and type(k) is int and 0<=k<=29052,'layout or step')
    return LAYOUTS[layout]-(10_027_008 if k==0 else 0)

FULL=917_000_000
WEIGHTS=305_579_520
MAXMETA=500_000
RESERVE=1_100_000_000
SLOTS=24
BACKLOG=16_000_000_000
SHAPE='985e6bd2fcdde470d87c8bc7a5a7fc738cf5eee6acf9cd85c16d64094a066e08'


def require(test,reason):
    if not test:
        raise ValueError(reason)


def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(h):
    return isinstance(h,str) and bool(re.fullmatch('[0-9a-f]{64}',h))


def syncdir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path,data):
    tmp=path.with_name(path.name+'.writing')
    with tmp.open('xb') as f:
        require(f.write(data)==len(data),'short write')
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp,path)
    tmp.unlink()
    syncdir(path.parent)


def ref(path):
    require(path.is_file() and not path.is_symlink(),'unsafe file')
    size=0
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(4<<20),b''):
            size+=len(part)
            h.update(part)
    require(0<size==path.stat().st_size,'file changed')
    return [size,h.hexdigest()]


def tier(policy,k):
    require(policy in ('D8','R20') and type(k) is int and 0<=k<=29052,'policy or step')
    if k==29052 or k%(8 if policy=='D8' else 20)==0:
        return 'full'
    return 'weights' if policy=='D8' else 'observation'


def identity(binding):
    require(set(binding)=={'shape','panel','policy','training','runtime','schema','attempt','layout','score'},'identity')
    require(binding['shape']==SHAPE and binding['policy'] in ('R20','D8'),'workload')
    require(binding['layout'] in LAYOUTS and binding['score']=='binding-v2','wrong score contract')
    require(all(digest(h) for k,h in binding.items() if k not in ('policy','layout','score')),'unbound hash')
    return sha(canonical(binding))


def packet(root,bind,k,t,record,previous,observation,snapshot,layout):
    """Observation is an immutable bytes-like object from the GPU packer."""
    folder=root/str(k)
    folder.mkdir(mode=0o700)
    syncdir(root)
    require(digest(record) and digest(previous) and digest(bind),'pin')
    require(len(observation)==extent(layout,k),'observation framing')
    publish(folder/'observation',observation)
    parts={'observation':ref(folder/'observation')}
    require(parts['observation'][1]==sha(observation),'observation readback')
    if t!='observation':
        parts.update(snapshot(folder,k,t))
    body=dict(version=2,binding=bind,layout=layout,step=k,tier=t,previous=previous,
              pre=k-1 if k else None,post=k,record=record,parts=parts)
    raw=canonical(body)
    validate(body,k,t,bind,previous,record,layout)
    publish(folder/'manifest',raw)
    require((folder/'manifest').read_bytes()==raw,'manifest readback')
    return body


def validate(body,k,t,bind,previous,record,layout):
    parts=body['parts']
    require(body==dict(version=2,binding=bind,layout=layout,step=k,tier=t,previous=previous,
            pre=k-1 if k else None,post=k,record=record,parts=parts),'wrong chain')
    require(all(digest(h) for h in (bind,previous,record)),'bad commitment')
    require(t in ('observation','weights','full'),'tier')
    wanted={'observation'} if t=='observation' else {'observation','snapshot','state'}
    require(set(parts)==wanted,'coverage')
    for size,h in parts.values():
        require(type(size) is int and size>0 and digest(h),'invalid extent')
    require(parts['observation'][0]==extent(layout,k),'observation extent')
    if t!='observation':
        require(parts['state'][0]<=MAXMETA and
                (WEIGHTS<parts['snapshot'][0]<=FULL if t=='full' else parts['snapshot'][0]==WEIGHTS),
                'state extent')
    require(len(canonical(body))+parts.get('state',[0])[0]<=MAXMETA,'metadata budget')


class Paused(RuntimeError):
    """Terminal for this process. External custody must authorize a fresh run."""


class Spool:
    def __init__(self,root,binding,anchor,parent,remote,snapshot,permit,wait_s=120,
                 reclaim=None,clock=time.monotonic,continuation=None,first_observation=None):
        self.root=Path(root)
        self.bind=identity(binding)
        self.layout=binding['layout']
        self.policy=binding['policy']
        require(digest(parent),'need confirmed anchor')
        self.first_observation=first_observation
        if continuation is None:
            require(tier(self.policy,anchor)=='full','missing scheduled restart')
        else:
            require(digest(first_observation),'missing independently sealed first successor observation')
            a=continuation['A']
            require(continuation==dict(binding=self.bind,next_update=anchor+1,previous=parent,
                    terminal=False,replayed=True,A=a) and 0<=a<=anchor<29052,'unverified resume')
        self.anchor=self.last=self.F=anchor
        self.A=anchor if continuation is None else continuation['A']
        self.parent=self.head=parent
        self.remote=remote
        self.permit=permit
        self.snapshot=snapshot
        self.reclaim=reclaim
        self.clock=clock
        self.wait_s=wait_s
        self.inflight=None
        self.stopped=False
        self.lock=threading.Lock()
        self.failure=None
        self.rows={}
        self.jobs={}
        self.events=[]
        self.trace={}
        self.root.mkdir(mode=0o700)
        syncdir(self.root.parent)
        self.reserve=self.root/'pause.reserve'
        require(shutil.disk_usage(self.root).free>=BACKLOG+RESERVE+8_000_000_000,'disk headroom')
        with self.reserve.open('xb') as f:
            os.posix_fallocate(f.fileno(),0,RESERVE)
            os.fsync(f.fileno())
        syncdir(self.root)
        self.pool=ThreadPoolExecutor(max_workers=6)

    def fail(self,exc):
        with self.lock:
            if self.failure is None:
                self.failure=exc
                self.remote.freeze()

    def transfer(self,k,row):
        try:
            with self.lock:
                if self.failure is not None or self.stopped:
                    raise Paused('dispatch frozen')
            h=sha(canonical(row))
            receipt=self.remote.persist(self.root/str(k),row,self.trace[k])
            require(receipt==dict(binding=self.bind,step=k,manifest=h,committed=True),
                    'invalid journal ACK')
            return self.clock()
        except BaseException as exc:
            self.fail(exc)
            raise

    def reap(self,wait=False):
        while self.jobs:
            k=self.F+1
            future=self.jobs[k]
            if not wait and not future.done():
                break
            deadline=self.clock()+self.wait_s
            while not future.done():
                if self.failure is not None:
                    raise self.failure
                self.permit()
                if self.clock()>=deadline:
                    raise TimeoutError('admission deadline')
                time.sleep(.01)
            ack=future.result()
            row=self.rows[k]
            require(row['previous']==self.head,'frontier discontinuity')
            self.head=sha(canonical(row))
            self.F=k
            if row['tier']=='full':
                self.A=k
            self.trace[k].update(ack=ack,journal=True,readback=True)
            self.events.append(dict(k=k,ack=ack,F=k,A=self.A,ordered=self.clock()))
            del self.jobs[k],self.rows[k]
            # Only disposable local scratch after confirmed contiguous custody.
            if self.reclaim is not None:
                self.reclaim(self.root/str(k),row)
            self.trace[k]['free']=self.clock()
            wait=False

    def invalidate(self,exc):
        """A partially mutated trainer cannot certify a restart."""
        self.fail(exc)
        with self.lock:
            self.stopped=True
        self.pool.shutdown(wait=False,cancel_futures=True)
        publish(self.root/'INVALID',canonical(dict(last=self.last,inflight=self.inflight,
                F=self.F,A=self.A,failure=type(exc).__name__)))

    def begin(self,k):
        """Call BEFORE fetching the next batch, advancing the cursor or changing counters."""
        require(not self.stopped and self.inflight is None and k==self.last+1,'admission order')
        try:
            self.permit()
            size=extent(self.layout,k)+MAXMETA+{'observation':0,'weights':WEIGHTS,'full':FULL}[tier(self.policy,k)]
            start=self.clock()
            self.reap()
            while len(self.jobs)>=SLOTS or self.debt()+size>BACKLOG:
                self.reap(True)
            require(shutil.disk_usage(self.root).free>=8_000_000_000+size,'disk pressure')
            self.permit()
            with self.lock:
                if self.failure is not None:
                    raise self.failure
                self.inflight=k
            when=self.clock()
            self.trace[k]=dict(step=k,due=start,admit=when,wait=when-start,
                               full=tier(self.policy,k)=='full')
            self.events.append(dict(k=k,admit=when,request=start,slots=len(self.jobs),
                                    debt=self.debt()))
        except BaseException as exc:
            self.fail(exc)
            self.pause()

    def debt(self):
        return sum(len(canonical(r))+sum(v[0] for v in r['parts'].values()) for r in self.rows.values())

    def accepted(self,k,record,observation):
        """After Reference checks, at immutable post-update boundary, even if upload failed."""
        require(not self.stopped and self.inflight==k==self.last+1,'post-update order')
        if k==self.anchor+1 and self.first_observation is not None:
            if sha(observation)!=self.first_observation:
                exc=ValueError('first resumed F/P differs')
                self.invalidate(exc)
                raise exc
        self.last=k
        self.inflight=None
        try:
            t=tier(self.policy,k)
            row=packet(self.root,self.bind,k,t,record,self.parent,observation,self.snapshot,self.layout)
            self.rows[k]=row
            self.trace[k].update(size=len(canonical(row))+sum(v[0] for v in row['parts'].values()),
                                 local=self.clock())
            self.parent=sha(canonical(row))
            self.events.append(dict(k=k,local=self.clock(),bytes=self.debt()))
            if self.failure is not None:
                raise self.failure
            self.permit()
            self.jobs[k]=self.pool.submit(self.transfer,k,row)
            self.reap()
            if k==self.anchor+1 and self.first_observation is not None:
                while self.jobs:
                    self.reap(True)
        except BaseException as exc:
            self.fail(exc)
        if self.failure is not None:
            self.pause()

    def finish(self):
        require(not self.stopped and self.inflight is None,'unsafe drain')
        try:
            while self.jobs:
                self.reap(True)
            self.pool.shutdown()
            require(self.F==self.last and not self.rows and self.failure is None,'unsealed tail')
            self.stopped=True
            return self.F,self.A,self.head
        except BaseException as exc:
            self.fail(exc)
            self.pause()

    def pause(self):
        """Only the trainer thread snapshots. Never wait for a remote ACK to pause."""
        with self.lock:
            require(not self.stopped and self.inflight is None,'not an accepted boundary')
            self.stopped=True
        self.remote.freeze()
        self.pool.shutdown(wait=False,cancel_futures=True)
        # No subsequent receipt may retire any member of this frozen suffix.
        import traceback
        frames=[dict(source=Path(f.filename).name,line=f.lineno,operation=f.name)
                for f in traceback.extract_tb(self.failure.__traceback__)]
        diag=dict(version=1,binding=self.bind,F=self.F,A=self.A,last=self.last,
                  head=self.head,failure=type(self.failure).__name__)
        try:
            self.reserve.unlink()
            syncdir(self.root)
            publish(self.root/'STOP',canonical(dict(diag,frames=frames)))
            # Snapshot first, even if the observation writer failed locally.
            restart=self.root/'restart'
            restart.mkdir(mode=0o700)
            syncdir(self.root)
            require(self.last>=0,'W0 was never admitted')
            parts=self.snapshot(restart,self.last,'full')
            suffix=[]
            previous=self.head
            for k in range(self.F+1,self.last+1):
                row=self.rows[k]
                validate(row,k,tier(self.policy,k),self.bind,previous,row['record'],self.layout)
                for key,value in row['parts'].items():
                    require(ref(self.root/str(k)/key)==value,'unreadable outstanding file')
                previous=sha(canonical(row))
                require(ref(self.root/str(k)/'manifest')[1]==previous,'local chain')
                suffix.append(previous)
            require(previous==self.parent,'unsealed update')
            for key,value in parts.items():
                require(ref(restart/key)==value,'restart readback')
            require(set(parts)=={'state','snapshot'} and WEIGHTS<parts['snapshot'][0]<=FULL
                    and parts['state'][0]<=MAXMETA,'pause state')
            info=dict(diag,restart=parts,suffix=suffix,end=previous)
            publish(self.root/'paused.json',canonical(info))
            require((self.root/'paused.json').read_bytes()==canonical(info),'ticket')
        except BaseException as secondary:
            # Never claim recoverability after disk loss, incomplete local rows or CUDA failure.
            try:
                publish(self.root/'INCOMPLETE',canonical(dict(diag,error=type(secondary).__name__)))
            finally:
                raise Paused('incomplete local custody, require prior authenticated anchor') from secondary
        raise Paused('local restart sealed, independent verification pending') from self.failure

