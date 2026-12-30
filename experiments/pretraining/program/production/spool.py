"""Bounded producer, ordered commit, explicit drain. Never discard an unacknowledged suffix."""
import time,shutil,os,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import deque
from control import manifest,descriptor,intent,receipt,durable,namespace
from v3 import tier,SIZE,extent,sha,canonical,require,pin,step
SLOTS=32
CAPACITY=16000000000
RESCUE=1200000000
FREE=8000000000

def reservation(k):
    return extent(k)+SIZE[tier(k)]+600000

class Spool:
    def __init__(self,root,run,binding,start,parent,save,authority,transport,refs,origin,retain=False):
        self.root=Path(root)
        self.root.mkdir(mode=0o700)
        self.run,self.binding=run,binding
        namespace(run,binding)
        self.local=self.F=start
        self.head=self.verified=parent
        self.refs=refs
        self.save,self.auth,self.transport=save,authority,transport
        self.origin=origin
        self.pending=deque()
        self.jobs=ThreadPoolExecutor(6)
        self.commit=ThreadPoolExecutor(1)
        self.tail=None
        self.owed=0
        self.current=None
        self.stopped=False
        self.retain=retain
        self.trace={}
        self.mask=None

    def seal(self,doc,job,journal,previous):
        k=doc['step']
        proof=job.result(timeout=300)
        self.trace[k]['verified']=time.monotonic()
        if previous:require(previous.result(timeout=300)==doc['previous'],'previous')
        if journal:require(journal.result(timeout=100) is True,'receipt')
        raw=canonical(doc)
        require(self.auth.confirm(k,raw,proof)==sha(raw),'ordered seal')
        self.trace[k]['ack']=time.monotonic()
        return sha(raw)

    def retire(self,wait):
        while self.pending and (wait or self.pending[0][1].done()):
            doc,job,folder,n=self.pending[0]
            proof=job.result(timeout=300)
            k=doc['step']
            raw=canonical(doc)
            require(k==self.F+1 and doc['previous']==self.verified,'order')
            require(proof==sha(raw),'ordered return')
            self.F,self.verified=k,proof
            self.owed-=n
            self.pending.popleft()
            if not self.retain:
                require(folder==self.root/str(k) and not folder.is_symlink(),'scratch')
                shutil.rmtree(folder)
            self.trace[k]['free']=time.monotonic()
            wait=False

    def begin(self,k):
        require(not self.stopped and self.current is None and k==self.local+1,'boundary')
        due=time.monotonic()
        n=reservation(k)
        self.retire(False)
        while len(self.pending)>=SLOTS or self.owed+n>CAPACITY: self.retire(True)
        require(shutil.disk_usage(self.root).free>=FREE+RESCUE+n,'free margin')
        admitted=time.monotonic()
        ident=self.auth.reserve(k,n)
        self.current=(k,n,ident)
        self.mask=None
        self.trace[k]=dict(step=k,due=due,admit=admitted,wait=admitted-due,slots=1+len(self.pending),debt=self.owed)
        if k:
            raw=intent(self.binding,self.refs[k]['input'],ident,k,self.origin,time.monotonic_ns())
            self.auth.journal(ident,'intent',raw)

    def accepted(self,k,record,observation):
        number,n,ident=self.current
        require(k==number and sha(canonical(self.refs[k]))==record and len(observation)==extent(k),'Reference')
        folder=self.root/str(k)
        folder.mkdir(mode=0o700)
        durable(folder/'observation',observation)
        require(sha((folder/'observation').read_bytes())==sha(observation),'local return')
        parts={'observation':descriptor(observation)}
        if tier(k)!='observation':
            saved=self.save(folder,k,'full' if not k else tier(k))
            for name in ('snapshot','state'):
                p=descriptor((folder/name).read_bytes())
                require([p['size'],p['sha256']]==saved[name],'state return')
                parts[name]=p
        doc=manifest(self.run,self.binding,k,self.head,record,parts)
        raw=canonical(doc)
        durable(folder/'manifest',raw)
        require((folder/'manifest').read_bytes()==raw,'manifest reread')
        size=len(raw)+sum(x['size'] for x in parts.values())
        require(size<=n,'reservation')
        if k:
            from reader import doc as json_region,offsets
            i=offsets(k)['T']
            meta,_=json_region(observation[i:i+3584])
            self.mask=meta['mask']
            require(meta['verification']==record,'row')
            ticket=self.auth.journal(ident,'receipt',receipt(self.mask,record,sha(raw),k,time.monotonic_ns()))
        self.local,self.head=k,sha(raw)
        self.owed+=n
        self.trace[k].update(size=size,published=time.monotonic())
        self.current=None
        task=self.jobs.submit(self.transport.persist,folder,doc)
        self.tail=self.commit.submit(self.seal,doc,task,ticket if k else None,self.tail)
        self.pending.append((doc,self.tail,folder,n))

    def drain(self):
        while self.pending: self.retire(True)
        require(self.local==self.F and not self.owed and self.current is None,'debt')
        return self.verified

    def invalidate(self,exc):
        self.stopped=True
        ticket=dict(reason=type(exc).__name__,F=self.F,head=self.verified,local=self.local,
                    last=self.head,unresolved=self.current,missing=[d['step'] for d,*_ in self.pending])
        durable(self.root/'halt.json',canonical(ticket))
        if self.current and self.current[0]:
            k,_,ident=self.current
            self.auth.journal(ident,'receipt',receipt('0'*64,'0'*64,'0'*64,k,time.monotonic_ns(),0,1,0,1))
    def close(self):
        self.jobs.shutdown(wait=True,cancel_futures=self.stopped)
        self.commit.shutdown(wait=True,cancel_futures=self.stopped)
        self.transport.close()

