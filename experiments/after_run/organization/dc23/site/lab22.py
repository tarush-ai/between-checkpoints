"""Bounded 60M trainer replay. Never emit training examples, logits or raw gradients."""
import contextlib,json,time,os,random,inspect,functools
import torch as t
import historical as h,bench21 as base,components21 as fields
from bench21 import tick
from metrics18 import T
def replace(obj,key,fn,st):
    prev=getattr(obj,key)
    setattr(obj,key,fn)
    st.callback(setattr,obj,key,prev)
def controls(s,c,st,meta):
    import triton.runtime.cache as cache
    a=c['arm']
    tr=s.tr
    if a=='FC':
        assert cache.random is random
        replace(cache,'random',random.SystemRandom(),st)
    if a=='loader' or a=='isolated':
        # Only construct the native iterator. Zero workers. Never request a row.
        assert tr.train_loader.num_workers==0
        if a=='loader':replace(tr.train_loader,'generator',None,st)
        before=tick()
        iterator=iter(tr.train_loader)
        meta['iterator_s']=tick()-before
        del iterator
    if a=='cache':
        assert cache.random is not random
        replace(cache,'random',random,st)
    if a=='defaultFA':
        from flash_attn import flash_attn_func
        for block in tr.model.transformer.blocks:replace(block,'flash_attn_func',flash_attn_func,st)
    if a=='dispatch' or 'dispatch' in c.get('parts',[]):
        assert t.are_deterministic_algorithms_enabled()
        t.use_deterministic_algorithms(False)
        st.callback(t.use_deterministic_algorithms,True)
    if a=='noop':
        meta['calls']=[0]*16
        for i,b in enumerate(tr.model.transformer.blocks):
            def hook(m,args,y,i=i):meta['calls'][i]+=1
            st.callback(b.act.register_forward_hook(hook).remove)
    if a.startswith('m') and a[1:].isdigit():
        size=int(a[1:])
        assert 96%size==0
        replace(tr.cfg,'device_train_microbatch_size',size,st)
        replace(tr.cfg,'device_train_grad_accum',96//size,st)
        meta['accumulation']=tr.cfg.device_train_grad_accum
    if a not in ('D','D2','U','F','FW','FC','noop','loader','isolated','cache','dispatch','defaultFA','window','fenced','trace','all','tap','attn','probes','group') and not (a.startswith('m') and a[1:].isdigit()):
        import variants22
        variants22.install(s,c,st,meta)
    if a=='tap' and c.get('parts'):
        import variants22
        assert 'dispatch' not in c['parts']
        variants22.install(s,c,st,meta)
    assert t.utils.deterministic.fill_uninitialized_memory
    meta.update(workspace=os.getenv('CUBLAS_WORKSPACE_CONFIG'),dispatch=t.are_deterministic_algorithms_enabled(),
        defensive=t.utils.deterministic.fill_uninitialized_memory,micro=tr.cfg.device_train_microbatch_size,
        private_names=cache.random is not random,fa=isinstance(tr.model.transformer.blocks[0].flash_attn_func,functools.partial))
completed=0
def advance(tr,b):
    global completed
    tr.global_step+=1
    tr.global_train_examples_seen_this_epoch+=96
    tr.global_train_tokens_seen+=196608
    result=tr.train_step(b,reduce_global_loss=tr.should_log_this_step())
    completed+=1
    return result
def grads(tr):
    return {n:h.ref.td(p.grad) for n,p in tr.model.named_parameters()}
def witness(tr,st,w):
    clip=tr.optim.clip_grads_and_collect_metrics
    def before(*a,**kw):
        w['pre']=grads(tr)
        r=clip(*a,**kw)
        w['post']=grads(tr)
        return r
    replace(tr.optim,'clip_grads_and_collect_metrics',before,st)
    for j,b in enumerate(tr.model.transformer.blocks):
        def tap(m,args,y,j=j):
            if str(j) not in w:
                w[str(j)]=[h.ref.td(y)]
                def back(g):w[str(j)].append(h.ref.td(g))
                y.register_hook(back)
        st.callback(b.act.register_forward_hook(tap).remove)
def run(s,c):
    tr=s.tr
    t.cuda.set_per_process_memory_fraction(.88)
    info=base.inputs(s,c['steps'])
    out=dict(item=c,parent=s.parent,parent_sha=h.inputs['snap'+str(c['parent'])][1]['sha256'],bank=info,
        provenance=base.provenance(tr,c),policy={},witness={},rows=[],metrics=[],saves=[])
    with contextlib.ExitStack() as st:
        before=tick()
        controls(s,c,st,out['policy'])
        out['install_s']=tick()-before
        if c['mode']=='recovery':
            import recovery22
            recovery22.run(s,c,out)
            return out
        if 'observer' in c:
            import replay23
            replay23.run(s,c,out,st)
            return out
        try:train(s,c,out)
        except t.cuda.OutOfMemoryError:
            if c['arm']!='m96':raise
            out.update(unsupported='allocator limit',peak=t.cuda.max_memory_allocated(),reserved=t.cuda.max_memory_reserved())
    return out
def train(s,c,out):
    tr=s.tr
    mode=c['mode'];arm=c['arm']
    warm=c['warm']
    start=c['parent']
    exact=arm in ['D','D2','noop','fenced','isolated','trace','tap','all','group'] or mode=='restart'
    dev=[]
    # Prestaging is outside trainer and separate from end-to-end clock.
    begin=tick()
    batches=[base.decode(start+1+i) for i in range(c['steps'])]
    out['stage_s']=tick()-begin
    if mode=='trace':
        import trace22
    if mode=='pilot':
        import pilot22
    for off,b in enumerate(batches):
        k=start+off+1
        rec=s.records[str(k)]
        if off==warm:
            t.cuda.reset_peak_memory_stats()
            startwall=tick()
        if arm in ('window','fenced') and off>=warm:
            if arm=='fenced':tick()
            m=advance(tr,b)
            if arm=='fenced':tick()
            out['metrics'].append(m)
            if off==c['steps']-1:
                out['window_s']=tick()-startwall
                h.check.verify(tr,rec,b,m['train/CrossEntropyLoss'])
            continue
        with contextlib.ExitStack() as st:
            if off==0 and arm!='m96':
                witness(tr,st,out['witness'])
            if mode=='proof':
                import proof22
                proof={}
                proof22.arm(tr,st,proof)
            if mode=='trace' and off==warm:trace22.begin(s,c,st,out,b)
            if mode=='pilot' and off==warm:pilot22.begin(s,c,st,out,b)
            if mode=='alloc' and off==warm:
                import peak22
                peak22.before(tr,st,out)
            a=tick()
            m=advance(tr,b)
            z=tick()
            if mode=='alloc' and off==warm:peak22.end(out)
            loss=m['train/CrossEntropyLoss']
            if mode=='proof':
                proof22.finish(proof)
                out.setdefault('proof',[]).append(proof)
            if mode=='trace' and off==warm:trace22.after(s,c,st,out,b,loss)
            if mode=='pilot' and off==warm:pilot22.after(s,c,st,out,b,loss)
        after=tick()
        if exact:h.check.verify(tr,rec,b,loss)
        dev.append(fields.check(tr,b,loss,rec))
        checked=tick()
        out['rows'].append([k,out['bank']['rows'][off][2],z-a,checked-after,loss,tr.optim.param_groups[0]['lr']])
        out['metrics'].append(m)
        if off%10==9:print('update',k,flush=True)
    out.update(wall_s=tick()-startwall,peak=t.cuda.max_memory_allocated(),reserved=t.cuda.max_memory_reserved(),
        component_test=fields.finish(dev),endpoint=h.ref.state(tr),format=['step','valid','train_s','checks_s','loss','lr'])
    if arm in ('window','fenced'):
        assert all(y['train/CrossEntropyLoss']==s.records[str(start+i+1)]['loss'] for i,y in enumerate(out['metrics']))
    if c.get('save'):
        assert c['steps']==20 and c['line']=='D' and out['component_test']['exact_all']==20
        out['full']=base.save(tr,k,'D',True)
    if arm=='noop':assert out['policy']['calls']==[2*c['steps']]*16
    if mode=='restart':assert out['component_test']['exact_all']==20

