"""Continuity tests across replay segments."""
import time
from pathlib import Path
import torch as t
from escrow import Spool,identity,canonical,require,sha,ref
from reference import accepted_step,snapshot
from origin import NATIVE,initial,compare


class History:
    """Use on all writers AND read-only replay workers, with authenticated staged members."""
    def __init__(self,tr,archive,emit):
        self.tr,self.archive,self.emit=tr,archive,emit
        self.segment=None
        self.checked=[]
        self.pending=[]
        tr.reference_archive=archive

    def __call__(self,k,tr,native):
        require(tr is self.tr and tr.global_step==k and 1<=k<=29052,'archive clock')
        if k in NATIVE:
            compare(tr,k,self.archive)
            self.checked.append(k)
            self.pending.append(dict(native=k,verified=True))
        if k<=5000:
            first=(k-1)//250*250
            if self.segment!=first:
                name=f'observer-{first:05d}.bin'
                h=self.archive['out/Replay/'+name]
                require(ref(Path(name))==[250*589824,h['sha256']] and h['size']==250*589824,
                        'archive member')
                self.segment=first
            with Path(f'observer-{first:05d}.bin').open('rb') as f:
                f.seek((k-first-1)*589824)
                expected=f.read(589824)
            from check02 import raw
            actual=t.stack(native.summaries).contiguous().view(t.uint8).flatten()
            require(len(expected)==589824 and t.equal(actual,raw(expected)),'archive summary')
            if k==5000:
                self.pending.append(dict(step=k,last_archive_match=True))
        elif k==5001:
            self.pending.append(dict(step=k,natural_archive='unavailable',reference_checks='continue',
                           new_observation='locally sealed',native_checks='continue'))

    def flush(self):
        for item in self.pending:
            self.emit(item)
        self.pending.clear()


def launch(tr,recorder,root,binding,remote,records,attempts,labels,telemetry,archive,
           permit,genesis,gate,emit,reclaim):
    """Enter inside deterministic Reference Trainer.fit with load_path=None.
    gate is a release-bound, fail-closed controller callback, never a worker flag.
    No enclosing release controller or real panel is distributed here.
    """
    require(__debug__ and t.cuda.device_count()==1 and tr.global_step==0 and
            tr.max_steps==29032 and binding['policy']=='R20' and recorder.tr is tr and
            recorder.binding==binding and remote.bind==identity(binding) and
            binding['training']!=sha(b'pressure-only-v1'),'scope')
    require(set(records)==set(range(29053)) and len(set(NATIVE))==30 and
            set(attempts)==set(range(1,29053)) and
            all(type(attempts[i]) is int and 0<=attempts[i]<10**9 and
                (i==1 or attempts[i]>attempts[i-1]) for i in attempts),'attempt schedule')
    require(callable(reclaim),'bounded scratch reclamation required')
    require(gate('fresh',0,remote.bind) is True,'production start rejected')
    recorder.checks=history=History(tr,archive,emit)
    # The separate journal begins at -1 and binds this complete W0 before U1.
    head=initial(root/'initial',tr,recorder,binding,remote,genesis,records,permit)
    require(gate('origin',0,head) is True,'initial admission')
    spool=Spool(root/'live',binding,0,head,remote,snapshot(tr,binding),permit,reclaim=reclaim)
    start=time.monotonic()
    try:
        for k in range(1,29053):
            accepted_step(spool,recorder,tr,records[k],labels,telemetry,attempts[k])
            history.flush()
            if k in (12,5000):
                while spool.jobs:
                    spool.reap(True)
                require(spool.F==k and gate('prefix' if k==12 else 'transition',k,spool.head)
                        is True,'checkpoint release')
            if k%20==0 or k==29052:
                emit(dict(step=k,frontier=spool.F,anchor=spool.A,arrival=spool.trace[k],
                          bytes_outstanding=spool.debt(),slots=len(spool.jobs)))
        t.cuda.synchronize()
        training_end=time.monotonic()
        frontier,anchor,tail=spool.finish()
        drained=time.monotonic()
        require(frontier==anchor==29052 and set(history.checked)==set(NATIVE)-{0} and
                len(history.checked)==29 and not spool.debt(),'terminal coverage')
        require(gate('drained',frontier,tail) is True,'independent journal or inventory')
        emit(dict(training_end=training_end,drained=drained,start=start,head=tail,
                  full_terminal=True,cold_audit_required=True,accepted=False))
        return tail
    except BaseException as exc:
        if not spool.stopped:
            spool.fail(exc)
            if spool.inflight is None:
                spool.pause()
            else:
                spool.invalidate(exc)
        raise

