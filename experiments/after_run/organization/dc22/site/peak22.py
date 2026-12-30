"""Exploratory CUDA allocator witness. Never export addresses, examples, or frames."""
import os,torch as t
from lab22 import replace
def before(tr,st,out):
    a=t.cuda.memory
    history=a._record_memory_history
    meta=out['highwater']=dict(markers=[])
    def stop():
        history(enabled=None)
    # Begin recording after the first drain.
    st.callback(stop)
    # Drain completed pending frees on the allocator before the measured step.
    t.cuda.synchronize()
    tmp=t.empty(1,device='cuda')
    del tmp
    history(enabled='all',context='alloc',stacks='python',max_entries=120000)
    a.reset_peak_memory_stats()
    def mark(name):
        info=a.memory_stats()
        meta['markers'].append([name,a.memory_allocated(),a.max_memory_allocated(),info['requested_bytes.all.current'],info['requested_bytes.all.peak']])
    mark('entry')
    # Trace at explicit regions to cross-check allocation history attribution.
    for obj,n,label in [(tr.model.transformer.ff_out,'forward','head'),(tr,'loss_fn','loss'),
        (tr,'train_micro_batch','micro'),(t.autograd,'backward','backward'),
        (tr.optim,'clip_grads_and_collect_metrics','clip'),(tr.optim,'step','optimizer')]:
        def wrapper(*args,old=getattr(obj,n),tag=label,**kw):
            mark(tag+'.in')
            v=old(*args,**kw)
            mark(tag+'.out')
            return v
        replace(obj,n,wrapper,st)
def end(out):
    a=t.cuda.memory
    start=out['highwater']['markers'][0][3]
    t.cuda.synchronize()
    tmp=t.empty(1,device='cuda')
    del tmp
    info=a.memory_stats()
    out['highwater'].update(requested_peak=info['requested_bytes.all.peak'],requested_final=info['requested_bytes.all.current'])
    top=a.max_memory_allocated()
    final=a.memory_allocated()
    raw=a._snapshot()['device_traces'][0]
    a._record_memory_history(enabled=None)
    completed=[e for e in raw if e['action'] in ('alloc','free_completed')]
    alt=t.tensor([e['size'] if e['action']=='alloc' else -e['size'] for e in completed],device='cuda',dtype=t.long).cumsum(0)+start
    out['highwater'].update(complete_peak=int(alt.max()),complete_last=int(alt[-1]))
    events=[e for e in raw if e['action'] in ('alloc','free_requested')]
    assert 1<=len(events)<120000
    steps=t.tensor([e['size'] if e['action']=='alloc' else -e['size'] for e in events],device='cuda',dtype=t.long)
    usage=steps.cumsum(0)+start
    ix=int(usage.argmax())
    def describe(e):
        stack=[]
        for frame in e.get('frames',[]):
            name=os.path.basename(frame['filename'])
            if name.endswith('.py') and name!='peak22.py':
                stack.append(name+'#'+str(frame['line'])+'/'+frame['name'][:48])
        return dict(bytes=e['size'],calls=stack[:8])
    # Pointer lifetimes stay inside the disposable worker. Keep no allocator addresses.
    live={}
    for i,e in enumerate(events[:ix+1]):
        if e['action']=='alloc':live[e['addr']]=e
        else:live.pop(e['addr'],None)
    sizes=t.tensor([e['size'] for e in live.values()],device='cuda',dtype=t.long)
    biggest=sizes.argsort(descending=True)[:12].tolist()
    ordered=list(live.values())
    out['highwater'].update(events=len(events),index=ix,peak=top,final=final,peak_event=describe(events[ix]),
        reconstructed=int(usage[ix]),last=int(usage[-1]),before_peak=int(usage[ix-1]),carried=int(usage[ix]-sizes.sum()),
        additions=[describe(ordered[i]) for i in biggest],original_baseline=start)
