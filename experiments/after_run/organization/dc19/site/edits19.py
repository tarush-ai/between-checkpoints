"""Capture the five edited suffixes only. Fresh clean prefix per model state."""
import torch as t
import contextlib
from bench18 import advance,tick
from diagnostic18 import material
from capture19 import patch
from metrics18 import T,summary
import historical as h

def install(stack,obj):
    import instrument
    original=instrument.oracle.block
    block=instrument.block
    forward=obj.forward
    prefix={}
    static=[p.data_ptr() for p in obj.tr.model.parameters()]
    def clean(w,i,*args,**kw):
        y=original(w,i,*args,**kw)
        if i in (0,6):
            if i not in prefix:prefix[i]=t.empty_like(y[0])
            prefix[i].copy_(y[0])
        return y
    def edited(w,i,x,heads,edit):
        start=min([l for l,_ in heads]+([edit[0]] if edit else [16]))
        assert start in (1,7)
        if i<start:return prefix[start-1],None,None,None
        return block(w,i,x,heads,edit)
    patch(stack,instrument.oracle,'block',clean)
    patch(stack,instrument,'block',edited)
    base=forward()
    del base
    # x[mask] is a dynamic allocation in eager forward. Capture the same
    # immutable row indices once. Only edited calls use the tuple.
    ix=obj.valid.nonzero(as_tuple=True)
    def five():
        with contextlib.ExitStack() as st:
            patch(st,obj,'valid',ix)
            return [forward(i) for i in range(1,6)]
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(3):five()
    tick()
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=stream):batch=five()
    expected=[0]
    # CUDA graphs retain pointers, not the tensors behind those pointers.
    # Explicitly retain the dynamic-mask replacement across allocator reuse.
    keep=(ix,obj,stream,prefix)
    def dispatch(arm=0):
        assert keep[0][0].numel()==8192 and keep[1] is obj
        assert arm==expected[0]
        expected[0]=(arm+1)%6
        if arm==0:
            assert [p.data_ptr() for p in obj.tr.model.parameters()]==static
            return forward()
        if arm==1:graph.replay()
        return batch[arm-1]
    return dispatch
def measure(s,cfg,meta):
    import instrument
    true_block=instrument.block
    true_clean=instrument.oracle.block
    tr=s.tr
    obj,n=material(tr)
    assert not n
    baseline,_=material(tr)
    t0=tick()
    rng=t.cuda.get_rng_state()
    with contextlib.ExitStack() as st:
        graph=install(st,obj)
        setup=tick()-t0
        rows=[]
        # Separate object uses the immutable original block implementation.
        assert t.equal(rng,t.cuda.get_rng_state())
        for j in range(1,21):
            k=cfg['parent']+j
            b,pred=h.data(k)
            assert t.equal(tr.get_labels(b)!=-100,pred[:,:-1])
            loss=advance(tr,b)
            h.check.verify(tr,s.records[str(k)],b,loss)
            outputs={};times={}
            for arm in (('original','prefix','graph') if j%2 else ('graph','prefix','original')):
                with contextlib.ExitStack() as scope:
                    target=baseline
                    if arm=='original':
                        patch(scope,instrument,'block',true_block)
                        patch(scope,instrument.oracle,'block',true_clean)
                    elif arm=='graph':
                        target=obj
                        patch(scope,obj,'forward',graph)
                    tic=tick()
                    outputs[arm]=target.acquire('P5')
                    times[arm]=tick()-tic
            for name in ('prefix','graph'):instrument.compare(outputs[name],outputs['original'])
            rows.append([times[n] for n in ('original','prefix','graph')])
            del outputs
            if j%5==0:print('GRAPH',k,flush=True)
    costs=T(rows)[4:]
    diff=costs[:,1]-costs[:,2]
    return dict(item=cfg,arm='graph',endpoint=h.ref.state(tr),setup_s=setup,rows=rows,
        seconds=[summary(col) for col in costs.T],savings=summary(diff),
        break_even=float((setup/diff.mean()).ceil()) if diff.mean()>0 else None)
