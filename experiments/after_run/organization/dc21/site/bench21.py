"""Native calls only. Never emit examples or site values."""
from pathlib import Path
import time,hashlib,json,os,inspect,contextlib,functools
import torch as t
import historical as h
from experiments.after_run.organization.dc_v1.learning.restore import advance
def tick():
    t.cuda.synchronize()
    return time.perf_counter()
def genesis(tr,item):
    raw=h.raw('ai2')
    n=int.from_bytes(raw[:8],'little')
    assert 0<n<100000
    fields=json.loads(raw[8:8+n])
    fields.pop('__metadata__',None)
    bytes_=h.check.raw(raw[8+n:])
    weights=dict(tr.model.named_parameters())
    assert set(fields)=={'model.'+k for k in weights} and len(weights)==99
    bits=[]
    for name,x in weights.items():
        spec=fields['model.'+name]
        lo,hi=spec['data_offsets']
        assert spec['dtype']=='F32' and spec['shape']==list(x.shape)
        y=bytes_[lo:hi].view(t.float32).view_as(x)
        bits.append(t.stack([(x.view(t.int32)!=y.view(t.int32)).sum(),(x.view(t.int32)!=y.flip(0).view(t.int32)).sum()]))
    exact=t.stack(bits)
    assert bytes_.numel()==305579520 and exact[:,1].sum()>0
    return dict(item=item,public=h.sha(raw),names=list(weights),differences=exact[:,0].tolist(),
        elements=bytes_.numel()//4,wrong=int(exact[:,1].sum()),rng=h.ref.rng(tr))
def decode(k):
    # Second loader. Assemble words by byte lanes and detect equal runs via
    # rolling max pools, independent of check02's cumulative mismatch counts.
    fd=h.inputs['tokens'][0]
    data=os.pread(fd,393216,393216*(k-1))
    a=h.check.raw(data).view(96,2048,2).long()
    ids=a[:,:,0]+a[:,:,1]*256
    accept=t.ones(96,dtype=t.bool,device='cuda')
    for p in range(1,14):
        neq=ids[:,p:].ne(ids[:,:-p]).float()
        accept&=t.nn.functional.max_pool1d(neq[:,None],31*p,stride=1).flatten(1).amin(1).bool()
    return dict(input_ids=ids,instance_mask=accept)
def inputs(s,n):
    rows=[]; sig=[]; blocks=[]
    start=s.tr.global_step
    for k in range(start+1,start+n+1):
        b=decode(k)
        x,m=b['input_ids'],b['instance_mask']
        expected=h.check.batch(k)
        assert all(t.equal(expected[key],v) for key,v in b.items())
        h.check.check(k,dict(input=h.check.digest(x),mask=h.check.digest(m)),s.records[str(k)])
        labels=s.tr.get_labels(b)
        assert t.equal(labels,t.where(m[:,None],x[:,1:],-100))
        assert t.equal(labels.ne(-100).sum(),2047*m.sum()) and labels.ne(-100).sum()!=196608
        assert not t.equal(h.check.digest(x.roll(1,0)),h.check.digest(x))
        assert not t.equal(labels,t.where(m[:,None],x[:,:-1],-100))
        rows.append([k,int(m.sum()),int(labels.ne(-100).sum())])
        sig.append(t.stack([h.check.digest(x),h.check.digest(m),h.check.digest(labels)]))
        blocks.append(x)
    x=t.cat(blocks)
    # Compare candidate duplicates by every token. Preserve all occurrences.
    z=t.unique(x,dim=0)
    return dict(rows=rows,seals=h.ref.td(t.stack(sig)),duplicate_excess=len(x)-len(z),wrong_rejected=n)
def provenance(tr,cfg):
    from olmo.optim import CosWithWarmup
    from flash_attn import flash_attn_func
    check=lambda fn:h.sha(inspect.getsource(fn).encode())
    strict=cfg['line']=='D'
    fa=cfg['line']!='U'
    assert inspect.signature(flash_attn_func).parameters['deterministic'].default is False
    for b in tr.model.transformer.blocks:
        f=b.flash_attn_func
        assert (isinstance(f,functools.partial) and f.func is flash_attn_func and f.keywords=={'deterministic':True}) if fa else f is flash_attn_func
        assert not b.act._forward_hooks
    assert t.are_deterministic_algorithms_enabled()==strict
    assert (CosWithWarmup.get_lr.__name__=='<lambda>')==strict
    assert tr.cfg.fused_loss and tr.cfg.seed==6198 and tr.cfg.device_train_grad_accum==2
    assert check(type(tr).get_labels)==json.loads(Path('grant.json').read_bytes())['meta']['labels']
    return dict(fa_deterministic=fa,framework=strict,lr_tape=strict,tf32=t.backends.cuda.matmul.allow_tf32,
                loss=check(tr.loss_fn),step=check(type(tr).train_step),schedule=check(CosWithWarmup.get_lr),
                optimizer=check(type(tr.optim).step),advance=check(advance),labels=check(type(tr).get_labels),
                boot=h.sha(inspect.getsource(h.boot).encode()),native=os.environ['DC_NATIVE_SHA'])
def run(s,cfg):
    tr=s.tr
    k=cfg['parent']
    assert k==tr.global_step
    prof=provenance(tr,cfg)
    if cfg['mode']=='inputs':
        return dict(item=cfg,provenance=prof,parent=s.parent,bank=inputs(s,80))
    if cfg['mode']=='rng':
        import random,triton.runtime.cache as cache
        assert cfg['line']=='F' and cache.random is random
        class PrivateNames(random.SystemRandom):
            calls=0
            def randint(self,a,b):
                self.calls+=1
                return super().randint(a,b)
        cache.random=PrivateNames()
        result=execute(s,cfg,prof)
        result['filename_calls']=cache.random.calls
        return result
    return execute(s,cfg,prof)

def save(tr,k,line,full=False):
    from contract import View
    import state04
    start=tick()
    view=View("dc21-"+str(os.getpid()),k,'post_update',k,tr.model,tr.optim,None,t.cuda.current_stream())
    tensors,meta=h.joint.export(tr,view)
    tier='full' if full else 'weights'
    if not full:
        tensors={n:v for n,v in tensors.items() if n.startswith('model/')}
        for n in state04.FULL:meta.pop(n)
    if line!='D':
        assert line=='U' and not full
        meta.update(trajectory_id='dc21-disposable-'+str(os.getpid()),kernels='FA2.5.9.post1 default')
        state04.RUN=meta['trajectory_id']
    path=Path('full' if full else 'c'+str(k))
    writer=state04.Writer(path,k-1,tier=tier,slots=2,sync=True)
    try:writer.capture(k,tensors,meta)
    finally:pins=writer.close()
    desc=(path/f'{k}.json').read_bytes()
    assert h.sha(desc)==pins[k]
    j=json.loads(desc)
    if line=='D' and not full:assert j['sha256']==h.inputs['snap'+str(k)][1]['sha256'],('anchor',k)
    seal=dict(step=k,descriptor=pins[k],snapshot=j['sha256'],tier=tier,bytes=j['bytes'])
    with (path/'sealed').open('xb') as f:
        f.write(json.dumps(seal,sort_keys=True).encode());f.flush();os.fsync(f.fileno())
    fd=os.open(path,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
    assert json.loads((path/'sealed').read_bytes())==seal
    return dict(seal,write=writer.writes[0],capture=writer.events[0],elapsed=tick()-start)
def instrument(tr,cfg,st,d):
    if cfg.get('tap'):
        d['calls']=[0]*16
        for j,block in enumerate(tr.model.transformer.blocks):
            def tap(m,x,y,i=j):
                assert y.shape==(48,2048,1536)
                d['calls'][i]+=1
            st.callback(block.act.register_forward_hook(tap).remove)
    if cfg['mode']=='repeat':
        b=tr.model.transformer.blocks[15]
        orig=b.flash_attn_func
        def flash(q,k,v,**kw):
            y=orig(q,k,v,**kw)
            if 'q' not in d:
                def seal(key,x):
                    d[key]=h.ref.td(x)
                for key,x in zip(('q','k','v','out'),(q,k,v,y)):
                    seal(key,x)
                    st.callback(x.register_hook(lambda g,name='d'+key:seal(name,g)).remove)
            return y
        b.flash_attn_func=flash
        st.callback(setattr,b,'flash_attn_func',orig)
        clip=tr.optim.clip_grads_and_collect_metrics
        def before(*a,**kw):
            d['pre']={n:h.ref.td(p.grad) for n,p in tr.model.named_parameters()}
            return clip(*a,**kw)
        tr.optim.clip_grads_and_collect_metrics=before
        st.callback(setattr,tr.optim,'clip_grads_and_collect_metrics',clip)
def traced(pf):
    # CUPTI event times. Sum and union are different from wall and queue span.
    kernels=[e for e in pf.events() if 'CUDA' in str(e.device_type) and not e.name.lower().startswith(('memcpy','memset','[memory]'))]
    assert len(kernels)>50
    ts=t.tensor([[x.time_range.start,x.time_range.end] for x in kernels],device='cuda',dtype=t.float64)
    ts=ts[ts[:,0].argsort()]
    left,right=ts.T
    lengths=right-left
    assert lengths.min()>=0
    cover=(right-t.maximum(left,t.nn.functional.pad(right.cummax(0).values[:-1],(1,0),value=-1))).clamp_min(0)
    return dict(count=len(kernels),kernel_sum_us=float(lengths.sum()),kernel_union_us=float(cover.sum()),
                span_us=float(right.max()-left.min()),flash=sum('flash' in e.name.lower() for e in kernels))
def execute(s,cfg,prof):
    tr=s.tr; mode=cfg['mode']; line=cfg['line']
    k0=cfg['parent']; warm=cfg['warm']
    start=tick()
    # Admit before the clocks. Hash every occurrence against the source.
    info=inputs(s,cfg['steps'])
    preflight=tick()-start
    d={}; rows=[]; saves=[]; fields=[]
    with contextlib.ExitStack() as st:
        instrument(tr,cfg,st,d)
        for off in range(1,cfg['steps']+1):
            k=k0+off
            if off==warm+1:
                t.cuda.reset_peak_memory_stats()
                begin=tick()
            a=tick()
            b=decode(k)
            loaded=tick()
            trace=mode=='profile' and off==21
            if trace:
                from torch.profiler import profile,ProfilerActivity
                pf=profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA])
            with pf if trace else contextlib.nullcontext():
                before=tick()
                loss=advance(tr,b)
                after=tick()
            if trace:d['trace']=traced(pf)
            if line=='D':h.check.verify(tr,s.records[str(k)],b,loss)
            if mode in ('components','rng'):
                import components21
                assert line=='F'
                fields.append(components21.check(tr,b,loss,s.records[str(k)]))
            parity=tick()
            if mode=='bench' and k%20==0:
                z=save(tr,k,line)
                saves.append(z)
                print('SEALED',k,z['snapshot'],z['elapsed'],flush=True)
            done=tick()
            rows.append([k,info['rows'][off-1][2],loaded-a,after-before,parity-after,done-parity,done-a,loss,tr.optim.param_groups[0]['lr']])
        end=tick()
    peak=t.cuda.max_memory_allocated(); reserved=t.cuda.max_memory_reserved()
    if mode=='repeat':
        assert all(n in d for n in ('dq','dk','dv','dout','pre'))
        d['post']={n:h.ref.td(p.grad) for n,p in tr.model.named_parameters()}
        d['model']={n:h.ref.td(p) for n,p in tr.model.named_parameters()}
    assert tr.global_step==k0+cfg['steps']
    if cfg.get('tap'):assert d['calls']==[2]*16
    if cfg.get('extra'):d['full']=save(tr,k,'D',True)
    elapsed=end-begin
    if fields:d['component_test']=components21.finish(fields)
    endpoint=h.ref.state(tr)
    if k%20==0:
        snap,_=h.snapshot(k)
        weights=[(p.view(t.int32)!=snap['model/'+n].view(t.int32)).sum() for n,p in tr.model.named_parameters()]
        d['changed_elements']=int(t.stack(weights).sum())
        if line=='D':assert d['changed_elements']==0
    if mode=='bench':assert len(saves)==3
    return dict(item=cfg,parent=s.parent,parent_sha=h.inputs['snap'+str(k0)][1]['sha256'],endpoint=endpoint,provenance=prof,bank=info,
                group_lr=[s.loaded_lr,s.meta['lr']],preflight=preflight,environment=s.native,peak=peak,reserved=reserved,elapsed=elapsed,
                rows=rows,saves=saves,format=['W','valid','load','trainer','parity','save','service','CE','lr'],**d)
