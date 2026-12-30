"""S4 GPU-only measurements on isolated, authenticated W2500 ladders.
Callbacks receive a sealed Eval panel and a shifted-label source from Reference.
Timing is always separate from deterministic replay fields.
"""
import math
import time
from escrow import (BACKLOG,SLOTS,Spool,canonical,digest,extent,identity,
                    packet,require,sha,tier)


def prepare(tr,binding,archive,recorder,records,attempts,emit):
    import torch as t
    from check02 import verify
    from origin import compare
    from trajectory import History
    require(__debug__ and t.cuda.device_count()==1 and tr.global_step==2500 and
            binding['policy']=='R20' and binding['training']!=sha(b'pressure-only-v1') and
            binding['layout'] in ('X32','X32sites') and recorder.tr is tr and
            recorder.binding==binding,'S4 only')
    require(all(records[k]['step']==k and type(attempts[k]) is int and
                0<=attempts[k]<10**9 for k in range(2501,2629)) and
            all(attempts[k+1]>attempts[k] for k in range(2501,2628)), 'clock')
    compare(tr,2500,archive)
    verify(tr,records[2500])
    recorder.checks=History(tr,archive,emit)
    return identity(binding)


def observers(attempts,shifted_labels,ignore_index,source_pin):
    """Require the actual post-shift loss labels and the loader's ignore index.
    A target-only mask from the tokenizer is insufficient.
    """
    from check02 import digest as gpu_digest
    import torch as t
    require(callable(shifted_labels) and type(ignore_index) is int and digest(source_pin),'source')
    seen={}
    def labels(batch):
        require(not seen,'unconsumed mask')
        actual=shifted_labels(batch)
        ids=batch['input_ids']
        require(actual.is_cuda and actual.dtype==t.long and actual.shape==(96,2047) and
                ids.is_cuda and ids.shape==(96,2048),'label extent')
        keep=actual!=ignore_index
        require(t.equal(actual[keep],ids[:,1:][keep]) and
                not keep[~batch['instance_mask']].any(),'predictor join')
        result=t.nn.functional.pad(keep,(0,1),value=False)
        seen.update(mask=result)
        return result
    def telemetry(tr,batch,row,loss):
        k=tr.global_step
        mask=seen.pop('mask')
        require(k==row['step'] and tr.global_train_tokens_seen==196608*k and
                tr.global_train_examples_seen_this_epoch==96*k and math.isfinite(float(loss)),
                'accepted step')
        return dict(attempt=attempts[k],before=k-1,after=k,accepted=True,tokens=row['input'],
              mask=bytes(gpu_digest(mask).tolist()).hex(),
              order=dict(first_sequence=(k-1)*96,count=96,packed_bytes=(k-1)*393216),
              loss=float(loss),optimizer=sha(canonical(row['moments'])),
              successor=sha(canonical(row['weights'])),verification=sha(canonical(row)),
              T_d=dict(instances=row['mask'],loss_labels=source_pin,eligible=int(mask.sum()),
                       nonempty=int(mask.any(1).sum())),
              T_l=dict(lr=[group['lr'] for group in row['groups']],
                       rng=sha(canonical(row['rng'])),cursor=row['cursor'],tokens=row['tokens']))
    return labels,telemetry


class Local:
    """Unblocked matched producer. No remote calls and no artificial receipts."""
    def __init__(self,root,binding,parent,save,permit):
        self.root=root
        self.bind=identity(binding)
        self.binding=binding
        self.parent=parent
        self.save=save
        self.permit=permit
        self.last=2500
        self.inflight=None
        self.rows=[]
        self.invalid=False
        root.mkdir(mode=0o700)
        import shutil
        require(shutil.disk_usage(root).free>=BACKLOG+8_000_000_000,'local control disk')

    def begin(self,k):
        self.permit()
        require(not self.invalid and self.inflight is None and self.last+1==k<=2628,'control clock')
        self.inflight=k
        self.begin_time=time.monotonic()

    def accepted(self,k,record,data):
        self.permit()
        require(k==self.inflight,'training boundary')
        stamp=time.monotonic()
        row=packet(self.root,self.bind,k,tier('R20',k),record,self.parent,data,self.save,
                   self.binding['layout'])
        self.parent=sha(canonical(row))
        self.rows.append(dict(step=k,start=self.begin_time,packed=stamp,local=time.monotonic(),
             size=len(canonical(row))+sum(n for n,_ in row['parts'].values()),
             observation=row['parts']['observation'],record=record,full=row['tier']=='full'))
        self.last=k
        self.inflight=None

    def invalidate(self,exc):
        self.invalid=True


def offline(root,binding,parent,tr,recorder,records,labels,telemetry,attempts,permit,order):
    import torch as t
    from reference import accepted_step,snapshot
    require(order in ('AB','BA') and tr.global_step==2500 and recorder.tr is tr and
            recorder.binding==binding and tr.reference_archive is recorder.checks.archive,'control origin')
    stage=Local(root,binding,parent,snapshot(tr,binding),permit)
    t.cuda.synchronize()
    t.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    for k in range(2501,2629):
        accepted_step(stage,recorder,tr,records[k],labels,telemetry,attempts[k])
        recorder.checks.flush()
    t.cuda.synchronize()
    end=time.monotonic()
    require(len(stage.rows)==128 and not stage.invalid and stage.last==2628,'production control')
    return dict(binding=stage.bind,order=order,rows=stage.rows,elapsed=end-start,
                start=start,end=end,peak=t.cuda.max_memory_allocated(),
                reserved=t.cuda.max_memory_reserved(),unblocked=True)


def producer_clock(controls):
    """Use the fastest complete measured twenty-update interval across both orders."""
    from limits import vec
    require(set(controls)=={'AB','BA'} and
            controls['AB']['binding']==controls['BA']['binding'],'pair')
    clock={}
    for order,v in controls.items():
        rows=v['rows']
        require(v['unblocked'] is True and v['order']==order and len(rows)==128 and
                [r['step'] for r in rows]==list(range(2501,2629)),'128-step control')
        stamps=vec([row['start'] for row in rows]+[v['end']])
        gaps=stamps.diff()
        require((gaps>0).all(),'monotonic control')
        cycles=gaps[:120].reshape(6,20)
        clock[order]=cycles[cycles.sum(1).argmin()].tolist()
    require(all(a['observation']==b['observation'] and a['record']==b['record']
                for a,b in zip(controls['AB']['rows'],controls['BA']['rows'])),'control parity')
    return clock


class Delay:
    """A complete service hold on new requests after a verified empty boundary.
    No request is declared lost or retried. Prior pressure is scored separately.
    """
    def __init__(self,remote,seconds):
        require(seconds in (10,20),'outage scope')
        self.remote=remote
        self.seconds=seconds
        self.bind=remote.bind
        self.spool=None
        self.start=None
        self.end=None

    def freeze(self):
        self.remote.freeze()

    def persist(self,path,row,stamp):
        if row['step']>=2540:
            due=self.spool.trace[2540]['due']
            if self.start is None:
                self.start=due
                self.end=due+self.seconds
            while time.monotonic()<self.end:
                self.remote.permit()
                time.sleep(min(.01,max(0,self.end-time.monotonic())))
        return self.remote.persist(path,row,stamp)


def outage(root,binding,parent,tr,recorder,records,labels,telemetry,attempts,permit,
           remote,seconds,emit):
    import torch as t
    from reference import accepted_step,snapshot
    from limits import trace,catchup
    hold=Delay(remote,seconds)
    require(tr.global_step==2500 and tr is recorder.tr and binding==recorder.binding
            and identity(binding)==remote.bind,'outage bootstrap')
    spool=Spool(root,binding,2500,parent,hold,snapshot(tr,binding),permit)
    hold.spool=spool
    t.cuda.synchronize()
    start=time.monotonic()
    try:
        for k in range(2501,2629):
            if k==2540:
                # Isolate the fault from the ordinary, undisturbed service trace.
                while spool.jobs:
                    spool.reap(True)
                require(spool.F==2539 and spool.debt()==0,'pre-outage')
            accepted_step(spool,recorder,tr,records[k],labels,telemetry,attempts[k])
            recorder.checks.flush()
        t.cuda.synchronize()
        trained=time.monotonic()
        frontier,anchor,head=spool.finish()
        stop=time.monotonic()
        rows=[spool.trace[k] for k in range(2501,2629)]
        require(frontier==2628 and anchor==2620 and hold.start==spool.trace[2540]['due']
                and all(row['verified']>=hold.end for row in rows[39:]),'hold coverage')
        report=trace(rows,start,stop,trained,20,extent(binding['layout'],1),SLOTS,BACKLOG,'fault')
        restored=catchup(rows,hold.start,hold.end,20)
        envelope=catchup_paired(rows,hold.start,hold.end)
        blocked=max(x['wait'] for x in rows[39:])
        emit(dict(seconds=seconds,begin=hold.start,resume=hold.end,training_end=trained,
                  head=head,rows=rows,summary=report,catchup_seconds=restored,cycle_diagnostic=envelope,
                  wait=blocked,recovered=restored is not None and blocked<=.1))
        return restored
    except BaseException as exc:
        if not spool.stopped:
            spool.fail(exc)
            if spool.inflight is None:
                spool.pause()
            else:
                spool.invalidate(exc)
        raise


def catchup_paired(rows,begin,end):
    """After the hold, require a whole aligned R20 cycle back inside the measured
    pre-fault debt envelope, including oldest age and queue slots. Count real free
    times, never use ACK to release an occupied slot. Exclude the forced drain.
    """
    import torch as t
    from limits import vec
    require(len(rows)==128 and rows[39]['step']==2540 and rows[39]['due']==begin
            and end-begin>=10,'outage clock')
    due,free,size=vec([[z[k] for k in ('due','free','size')] for z in rows]).T
    require((due.diff()>0).all() and (free>=due).all(),'events')
    occupied=(due[None,:]<due[:,None]) & (free[None,:]>=due[:,None])
    debt=occupied.double()@size
    slots=occupied.sum(1)
    age=due-t.where(occupied,due[None,:],due[:,None]).min(1).values
    # U2520 through U2539, the last complete cycle before the hold at U2540.
    ref=slice(19,39)
    thresholds=t.stack((debt[ref].max(),slots[ref].max().double(),age[ref].max()))
    good=(debt<=thresholds[0])&(slots<=thresholds[1])&(age<=thresholds[2])
    first=t.arange(0,len(rows)-19,device='cuda')
    eligible=((first-39)%20==0)&(due[first]>=end)&good.unfold(0,20,1).all(1)
    if not eligible.any():
        return None
    index=first[eligible][0]
    return dict(return_s=(due[index]-end).item(),confirmed_s=(due[index+19]-end).item(),
                debt_limit=thresholds[0].item(),slots_limit=thresholds[1].item(),
                oldest_limit=thresholds[2].item())
