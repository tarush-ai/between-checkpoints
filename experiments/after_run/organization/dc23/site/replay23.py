"""Unchanged update, paired controls. All tensors and parity checks on the CUDA device."""
import contextlib,time,os,json
from pathlib import Path
import torch as t
import lab22,bench21 as base, historical as h,components21,proof22
from bench21 import tick

def empty_hooks(tr,st,event):
    seen=[];stream=t.cuda.Stream()
    def hook(m,args,y):
        assert y.is_cuda and y.shape==(48,2048,1536)
        def mark(x):
            if event:
                ready=t.cuda.current_stream().record_event()
                stream.wait_event(ready)
                x.record_stream(stream)
            seen.append(1)
        mark(y)
        def backward(g):mark(g)
        y.register_hook(backward)
    for b in tr.model.transformer.blocks:st.callback(b.act.register_forward_hook(hook).remove)
    def fence():
        if event:t.cuda.current_stream().wait_stream(stream)
        assert len(seen)==64
        seen.clear()
    return fence

def run(s,c,out,st):
    tr=s.tr
    cfg=c['observer'];start=c['parent'];count=c['steps'];warm=c['warm']
    assert start==tr.global_step and 0<=warm<count
    a=tick()
    batches=[base.decode(start+1+j) for j in range(count)]
    out['stage_s']=tick()-a
    a=tick()
    lane=None;fence=None;probe=None
    if cfg in ('noop','event'):fence=empty_hooks(tr,st,cfg=='event')
    elif cfg=='bare':pass
    elif cfg.startswith('test-'):
        import fixture23
        probe=fixture23.build(s,c,out,st)
    else:
        import stream23
        lane=stream23.Service(s,c,out,st)
    out.update(observer_setup_s=tick()-a,proof=[],records=[],format='step valid trainer_s checks_s loss lr arm_s observer_s total_s'.split())
    dev=[]
    for off,b in enumerate(batches):
        k=start+1+off
        row=s.records[str(k)]
        if off==warm:
            if lane:lane.drain()
            if probe and hasattr(probe,'drain'):probe.drain()
            tick();t.cuda.reset_peak_memory_stats()
            wall=tick()
        with contextlib.ExitStack() as scope:
            if c.get('proof') or (off==0 and warm):
                p={};proof22.arm(tr,scope,p)
            if probe:probe.before(off,b,scope)
            a=time.perf_counter()
            if lane:lane.begin(k,b)
            armed=time.perf_counter() if cfg in ('test-delay','test-serial') else tick()
            try:m=lab22.advance(tr,b)
            finally:
                if lane:lane.detach()
            if fence:fence()
            z=tick()
            loss=m['train/CrossEntropyLoss']
            if c.get('proof') or (off==0 and warm):
                proof22.finish(p);out['proof'].append(p)
            h.check.verify(tr,row,b,loss)
            dev.append(components21.check(tr,b,loss,row))
            checked=tick()
            if lane:lane.end(k,b,row,loss)
            if probe:probe.after(off,b)
            end=time.perf_counter()
        out['rows'].append([k,out['bank']['rows'][off][2],z-armed,checked-z,loss,tr.optim.param_groups[0]['lr'],armed-a,end-checked,end-a])
        if off%5==4:print('STEP',k,flush=True)
    if lane:lane.close()
    if probe:probe.close()
    final=tick()
    out.update(wall_s=final-wall,drain_s=final-end,peak=t.cuda.max_memory_allocated(),reserved=t.cuda.max_memory_reserved(),
        component_test=components21.finish(dev),endpoint=h.ref.state(tr))
    assert out['component_test']['exact_all']==count and tr.global_step==start+count
    assert h.ref.environment()==s.native
    if c['arm']=='combined':assert out['policy']['rotary_checks']==[[0,0]]*64
    if c.get('save'):
        assert count==20
        out['full']=base.save(tr,k,'D',True)
    print('FINISHED',cfg,out['wall_s'],out['peak'],len(out['records']),flush=True)
