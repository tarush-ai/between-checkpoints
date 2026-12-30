"""Disposable replay profiling. Complete native Reference verification stays on."""
import time,contextlib,io,json
from pathlib import Path
import torch as t
import historical as h
from bench18 import advance,publish,tick
D='cuda'

def material(tr):
    import instrument
    def load(key):return t.load(io.BytesIO(h.raw(key)),map_location=D,weights_only=True)
    z,d=load('short')['X32sites'],load('deploy')
    assert t.equal(z['ids'][:64],d['monitor']['N'][:64])
    assert t.equal(z['weight'],d['monitor']['weight'])
    excluded=h.doc('design')['units']
    assert len(set(excluded))==26
    mask=t.tensor(h.doc('dataset')['availability'],device=D,dtype=t.bool).reshape(16,1536)
    perm=lambda s:t.randperm(1536,device=D,generator=t.Generator(device=D).manual_seed(s))
    first=perm(61981204)
    a=first[~t.isin(first,t.tensor(excluded,device=D))][0]
    b=perm(61981205)[0]
    panel=instrument.Panel(tr,(z,d['core'],d['monitor']['source'][:64,-1],dict(edits=[int(a),int(b)])))
    # Never interrogate a reserved address. If necessary exercise the same
    # workload on allowed units and withhold the historical byte-parity claim.
    replacements={}
    edits=[]
    occupied={(l,u) for l,u,_ in panel.edits[1:] if bool(mask[l,u])}
    for e in panel.edits:
        if e is None:edits.append(None);continue
        l,u,i=e
        if not bool(mask[l,u]):
            if (l,u) not in replacements:
                r=next(x for x in mask[l].nonzero().flatten().tolist() if (l,x) not in occupied)
                occupied.add((l,r))
                replacements[l,u]=r
            u=replacements[l,u]
        edits.append((l,u,i))
    panel.edits=tuple(edits)
    return panel,len(replacements)

class Trace:
    def __init__(self):
        self.events=[]
    def __call__(self,tag):
        e=t.cuda.Event(enable_timing=True)
        e.record()
        self.events.append((tag,time.perf_counter(),e))
    def intervals(self):
        t.cuda.synchronize()
        marks=self.events
        assert len(set(n for n,_,_ in marks))==len(marks)
        return {n:[(v-u)*1e3,a.elapsed_time(b)] for (_,u,a),(n,v,b) in zip(marks,marks[1:])}

def measure(s,cfg,meta):
    from live13 import observers
    import reference,device
    assert cfg['steps']==20
    tr=s.tr
    arm=cfg['arm']
    from format19 import mask_data,redact,tensor,asbytes
    from bench18 import save
    import v3
    fields=v3.fields(1)
    valid=mask_data(h)
    assert arm in ('bare','noop','resident','p5','trace','tracebare','export')
    saves=[]
    parent=cfg['parent']
    if arm=='export':
        payload=[redact(tensor(h.raw('observation' if j==1 else 'export'+str(parent+j))),fields,valid) for j in range(1,21)]
    full=arm in ('p5','trace')
    tapped=arm=='resident' or full
    parent=cfg['parent']
    panel,replaced=material(tr) if full else (None,0)
    assert replaced==0
    labels,telemetry=observers({int(k):int(k) for k in s.records},tr.get_labels,-100,meta['labels'])
    out=[]
    profiles=[]
    captures={}
    for j in range(1,21):
        k=parent+j
        if j==5:
            tick()
            t.cuda.reset_peak_memory_stats()
        clock=Trace()
        rec=None
        trigger=arm in ('trace','tracebare') and j in (9,15)
        if trigger:
            from torch.profiler import profile,ProfilerActivity
            pf=profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA])
        else:pf=contextlib.nullcontext()
        with pf:
            tic=tick()
            clock('start')
            batch,pred=h.data(k)
            assert t.equal(pred[:,:-1],tr.get_labels(batch)!=-100)
            row=s.records[str(k)]
            clock('load')
            with contextlib.ExitStack() as stack:
                if arm=='noop':
                    def noop(mod,args,value):
                        handle=value.register_hook(lambda g:None)
                        stack.callback(handle.remove)
                    for block in tr.model.transformer.blocks:
                        stack.callback(block.act.register_forward_hook(noop).remove)
                if arm=='micro' and j==20:
                    def tap(mod,args,value):
                        captures['x']=value.detach().clone()
                        def grad(g):captures.update(g=g.detach().clone())
                        stack.callback(value.register_hook(grad).remove)
                    stack.callback(tr.model.transformer.blocks[7].act.register_forward_hook(tap).remove)
                if tapped:
                    rec=device.Recorder(tr,panel,'P5',meta['binding'],clock)
                    rec.audit=False
                    rec.first=parent+1
                    rec.begin(k,batch,labels(batch),k)
                    stack.callback(rec.detach)
                before=tick()
                clock('armed')
                loss=advance(tr,batch)
                dispatch=time.perf_counter()
                train=tick()
                clock('step')
            h.check.verify(tr,row,batch,loss)
            verified=tick()
            clock('verified')
            pin=None
            if tapped:
                packet=reference.telemetry_bytes(telemetry(tr,batch,row,loss),k,k)
                original=rec.taps.optimizer
                def measured():
                    clock('optimizer_enter')
                    y=original()
                    clock('optimizer_exit')
                    return y
                rec.taps.optimizer=measured
                if full:
                    blob=rec.end(packet)
                    assert len(blob)==51394784
                else:
                    a=rec.taps.result()
                    f=rec.native.result()
                    assert a['E'].shape==(96,16,1536) and f['F'].is_cuda
                    del a,f
            if arm=='export':blob=asbytes(payload[j-1])
            done=tick()
            clock('framed')
            if full:
                pin=h.sha(blob)
                assert replaced or pin==meta['obs'][str(k)],('historical disagreement',k,pin)
                blob=asbytes(redact(tensor(blob),fields,valid))
            if full or arm=='export':
                pin=h.sha(blob)
                publish(Path(f'p{k}.obs'),blob)
                del blob
            persisted=tick()
            clock('persisted')
        if j==20 and arm in ('p5','bare','noop','resident','export'):
            saves.append(save(tr,k))
            print('SEALED',k,saves[-1]['snapshot'],flush=True)
        if trigger:
            rows=[]
            for x in pf.key_averages():
                gpu=getattr(x,'self_device_time_total',getattr(x,'self_cuda_time_total',0))
                rows.append([x.key[:170],x.count,x.self_cpu_time_total,gpu])
            profiles.append(rows)
        out.append(dict(k=k,ms=[(b-a)*1e3 for a,b in [(tic,before),(before,dispatch),(dispatch,train),
              (before,train),(train,verified),(verified,done),(tic,done),(done,persisted),(tic,persisted)]],
              marks=clock.intervals(),digest=pin))
        if j%5==0:print('VERIFIED',arm,k,pin,flush=True)
    assert tr.global_step==parent+20 and h.ref.environment()==s.native
    data=dict(saves=saves,origin=s.parent,endpoint=h.ref.state(tr),environment=s.native,arm=arm,rows=out,
         format='input dispatch final_wait train verify extra through_wire persist total'.split(),
         peak=t.cuda.max_memory_allocated(),reserved=t.cuda.max_memory_reserved(),profiles=profiles,
         replacements=replaced,item=cfg)
    if arm=='micro':
        from micro18 import run
        data['micro']=run(captures,h.raw('observation'))
        assert data['endpoint']==h.ref.state(tr)
    return data
