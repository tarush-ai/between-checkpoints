"""Matched P0/P2 jobs with bounded queues and original native operands."""
import torch as t
import time,contextlib
from pathlib import Path
from bench18 import tick,advance,save
from diagnostic18 import material
from io19 import N,Lane,Saves,serialize,canon,put
from format19 import mask_data,redact,sha,tensor,asbytes
import historical as h
def patch(stack,obj,name,fn):
    prior=getattr(obj,name)
    setattr(obj,name,fn)
    stack.callback(setattr,obj,name,prior)

def share_prefix(stack,panel):
    import instrument
    original=instrument.oracle.block
    block=instrument.block
    forward=panel.forward
    cache={}
    arm=[0]
    def clean(w,i,*args,**kw):
        y=original(w,i,*args,**kw)
        if i<7:cache[i]=y[0]
        return y
    def edited(w,i,x,heads,edit):
        start=min([l for l,_ in heads]+([edit[0]] if edit else [16]))
        if i<start and i in cache:return cache[i],None,None,None
        return block(w,i,x,heads,edit)
    def apply(*a,**kw):
        if not a or a[0]==0:cache.clear()
        return forward(*a,**kw)
    patch(stack,instrument.oracle,'block',clean)
    patch(stack,instrument,'block',edited)
    patch(stack,panel,'forward',apply)

def measure(s,cfg,meta):
    import device,reference,v3,native
    from live13 import observers
    tr=s.tr
    parent=cfg['parent']
    mode=cfg['arm']
    assert mode in ('p0','p2','p3','sync','pool','prefix')
    live=mode!='p0'
    valid=mask_data(h)
    stepn=cfg['steps'];warm=cfg['warm']
    assert warm<stepn
    before=tick()
    t.cuda.reset_peak_memory_stats()
    checkpoint=Saves(any(k%240==0 for k in h.dates[1:]))
    packets=Lane(cfg.get('slots',2),N,synchronous=mode=='sync') if live else None
    if live:
        panel,replaced=material(tr)
        assert replaced==0
        labels,telemetry=observers({int(k):int(k) for k in s.records},tr.get_labels,-100,meta['labels'])
    setup=tick()-before
    rows=[]
    boot=0
    with contextlib.ExitStack() as stack:
        if live:
            patch(stack,device,'wire',lambda k,b,m,p,info:redact(serialize(k,b,m,p,info),v3.fields(k),valid))
            if mode in ('prefix','p2','p3'):share_prefix(stack,panel)
            if mode in ('p2','p3'):
                original=native.gradients
                which=[0]
                def refs(params):
                    which[0]+=1
                    if which[0]%3!=0:return original(params)
                    # post-clip q has no further in-place consumer. The original
                    # T512 optimizer check compares every value to preclip * c.
                    assert all(p.grad is not None and p.grad.dtype==t.float32 for p in params)
                    return [p.grad.detach() for p in params]
                patch(stack,native,'gradients',refs)
        if cfg.get('tap_side'):
            assert mode=='p2'
            import native19
            patch(stack,native,'Taps',native19.Taps)
            native19.gradients=native.gradients
            native19.side=t.cuda.Stream()
        if mode=='p3':
            import native19
            from guard19 import Gate
            gate=Gate(valid)
            patch(stack,native,'Taps',native19.Taps)
            native19.gradients=native.gradients
            native19.gate=gate
        for j in range(1,stepn+1):
            if j==warm+1:
                if live:packets.drain()
                checkpoint.sweep(True)
                begin=tick()
            a=time.perf_counter()
            k=parent+j
            b,pred=h.data(k)
            row=s.records[str(k)]
            support=int(pred.sum())
            assert t.equal(tr.get_labels(b)!=-100,pred[:,:-1])
            if mode=='p3':gate.at(k,b['instance_mask'])
            if live:
                rec=device.Recorder(tr,panel,'P5',meta['binding'],lambda n:None)
                rec.first=parent+1;rec.audit=False
                rec.begin(k,b,labels(b),k)
            armed=tick()
            try:loss=advance(tr,b)
            finally:
                if live:rec.detach()
            compute=tick()
            h.check.verify(tr,row,b,loss)
            checked=tick()
            if live:
                wire=rec.end(reference.telemetry_bytes(telemetry(tr,b,row,loss),k,k))
                packets.send(wire,Path(f'p{k}.obs'),k)
                del rec,wire
                if mode=='p3':gate.commit()
            framed=time.perf_counter()
            if k%20==0:checkpoint.capture(tr,k,h)
            checkpoint.sweep(False)
            end=tick()
            rows.append([k,support,armed-a,compute-armed,checked-compute,framed-checked,end-framed,end-a])
            if j%10==0:print('STEP',mode,k,flush=True)
        if mode in ('p2','p3'):assert which[0]==stepn*3
    writes=packets.close() if live else {}
    ck=checkpoint.close()
    final=tick()
    assert tr.global_step==parent+stepn and h.ref.environment()==s.native
    if live:assert [r['k'] for r in writes['rows']]==list(range(parent+1,parent+stepn+1))
    assert len(checkpoint.saves)==stepn//20
    out=dict(arm=mode,item=cfg,origin=s.parent,endpoint=h.ref.state(tr),environment=s.native,setup=setup,
        saves=checkpoint.saves,checkpoints=ck,packets=writes,rows=rows,elapsed=final-begin,drain=final-end,
        peak=t.cuda.max_memory_allocated(),reserved=t.cuda.max_memory_reserved(),
        format='step valid input trainer parity observer save total'.split())
    if mode=='p3':out['guard']=gate.close()
    return out
