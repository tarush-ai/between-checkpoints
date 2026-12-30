"""Separate CUPTI samples. Aggregate metadata only. No persistent profiler dumps."""
import torch as t,os,contextlib,collections,json,sys,shutil
import historical as h
from metrics18 import T
from bench21 import tick
from lab22 import replace
from pathlib import Path
from torch.profiler import profile,ProfilerActivity,record_function

def aggregate(pf):
    ev=pf.events()
    all_gpu=[e for e in ev if 'CUDA' in str(e.device_type)]
    # CUPTI annotation ranges can be marked "CUDA". They include nested work.
    dev=[e for e in all_gpu if not getattr(e,'is_user_annotation',False)
         and not e.name.startswith(('dc22/','DistributedDataParallel.', 'Optimizer.step#'))]
    kernel=[e for e in dev if not e.name.lower().startswith(('memcpy','memset','[memory]'))]
    assert len(kernel)>100
    a=T([[e.time_range.start,e.time_range.end] for e in kernel])
    a=a[a[:,0].argsort()]
    l,r=a.T
    prev=r.cummax(0).values[:-1]
    gaps=(l[1:]-prev).clamp_min(0)
    raw=[]
    def site(e):
        chain=[]
        while e and len(chain)<18:
            chain.append(e.name[:100])
            if e.name.startswith('dc22/') and len(chain)>1:break
            e=e.cpu_parent
        return ' < '.join(chain[:4]+([] if len(chain)<=4 else [chain[-1]]))
    def grouped(entries):
        ix={};rows=[]
        for name,*vals in entries:
            if name not in ix:ix[name]=len(ix)
            rows.append([ix[name],*vals])
        if not rows:return []
        z=T(rows)
        # Fixed reduction order on each named segment, no cross-stream sum used as elapsed.
        order=z[:,0].argsort(stable=True)
        ids=z[order,0].long()
        _,n=t.unique_consecutive(ids,return_counts=True)
        upto=t.cat([n.new_zeros(1),n.cumsum(0)])
        # Strict CUDA does not permit floating scans. Preserve ns and exact integer bytes.
        scale=z.new_tensor([1000.,1000.,1.][:z.size(1)-1])
        counts=(z[order,1:]*scale).round().long()
        prefix=t.cat([counts.new_zeros((1,counts.size(1))),counts.cumsum(0)])
        data=t.cat([n[:,None],(prefix[upto[1:]]-prefix[upto[:-1]])/scale],1)
        pick=data[:,1].argsort(descending=True)
        names=list(ix)
        return [[names[j],*row] for j,row in zip(pick.tolist(),data[pick].tolist())]
    for e in ev:
        if 'CUDA' in str(e.device_type):continue
        if e.name.startswith(('aten::','cuda','nccl','dc22/','autograd::')) or 'Backward' in e.name:
            mem=getattr(e,'self_device_memory_usage',getattr(e,'self_cuda_memory_usage',0))
            gpu=getattr(e,'self_device_time_total',getattr(e,'self_cuda_time_total',0))
            raw.append((site(e)+' '+str(e.input_shapes)[:120],e.self_cpu_time_total,gpu,mem))
    gpu=grouped([(e.name[:250],e.time_range.elapsed_us()) for e in dev])
    cpu=grouped(raw)
    return dict(removed_ranges=len(all_gpu)-len(dev),kernels=gpu,cpu=cpu,events=len(kernel),union_us=float(r.max()-l.min()-gaps.sum()),
        sum_us=float((r-l).sum()),span_us=float(r.max()-l.min()),uncovered_us=float(gaps.sum()),longest_gap_us=float(gaps.max()),
        launches=sum(e.name.startswith('cudaLaunchKernel') for e in ev),sync=sum('Synchronize' in e.name for e in ev),
        device_counters='not collected',ncu=bool(shutil.which('ncu')),perf_policy=Path('/proc/driver/nvidia/params').read_text().split('RmProfilingAdminOnly:')[-1].splitlines()[0][:20] if Path('/proc/driver/nvidia/params').is_file() else 'unknown')
def begin(s,c,stack,out,b):
    global session
    tr=s.tr
    session=dict(source=None,events={},rows=[],holders=[])
    if c['arm']=='tap':
        import device,panel22
        from live13 import observers
        meta=json.loads(Path('grant.json').read_bytes())['meta']
        panel,n=panel22.material(tr)
        assert n==0
        k=tr.global_step+1
        labels,telemetry=observers({k:k},tr.get_labels,-100,meta['labels'])
        rec=device.Recorder(tr,panel,'P5',meta['binding'],lambda z:None)
        rec.audit=False
        rec.first=k
        session.update(rec=rec,telemetry=telemetry,labels=labels,obs=meta['obs'][str(k)])
    def wrap(obj,n,label):
        old=getattr(obj,n)
        def call(*args,**kw):
            a=t.cuda.Event(enable_timing=True);z=t.cuda.Event(enable_timing=True)
            with record_function('dc22/'+label):
                mem=t.cuda.memory_allocated()
                a.record()
                result=old(*args,**kw)
                z.record()
                delta=t.cuda.memory_allocated()-mem
            session['events'].setdefault(label,[]).append((a,z,delta))
            return result
        replace(obj,n,call,stack)
    for block in tr.model.transformer.blocks:
        for n in ('att_proj','attn_out','ff_proj','ff_out','act','attn_norm','ff_norm'):
            wrap(getattr(block,n),'forward',n)
        wrap(block,'flash_attn_func','flash')
        if hasattr(block,'rotary_emb'):wrap(block.rotary_emb,'forward','rope')
    wrap(tr.model.transformer.ff_out,'forward','head')
    wrap(tr.optim,'step','optimizer')
    wrap(tr.optim,'clip_grads_and_collect_metrics','clip')
    wrap(tr,'train_micro_batch','micro_forward')
    wrap(t.autograd,'backward','backward')
    if c['arm']!='tap':
        def head(m,inp,y):
            assert y.shape==(48,2048,50304) and y.dtype==t.bfloat16
            session['source']=y
            session['alloc']=t.cuda.memory_allocated()
            session['rows'].append(dict(shape=list(y.shape),stride=list(y.stride()),dtype=str(y.dtype),size=y.numel()*y.element_size()))
            row=session['rows'][-1]
            def grad(g):
                row['adjoint_stride']=list(g.stride())
                session['holders'].append(g[:,-1].abs().amax())
            y.register_hook(grad)
        stack.callback(tr.model.transformer.ff_out.register_forward_hook(head).remove)
        old=tr.loss_fn
        def loss(x,*args,**kw):
            src=session.pop('source')
            row=session['rows'][-1]
            row.update(copy_shape=list(x.shape),copy_stride=list(x.stride()),copy_bytes=x.numel()*x.element_size(),
                contiguous=x.is_contiguous(),distinct=src.untyped_storage().data_ptr()!=x.untyped_storage().data_ptr(),
                destination_nbytes=x.untyped_storage().nbytes(),source_nbytes=src.untyped_storage().nbytes(),
                destination_offset=x.storage_offset(),allocated_since_head=t.cuda.memory_allocated()-session['alloc'])
            if c['arm']=='stride' or 'stride' in c.get('parts',[]):
                assert x.shape==(48*2048,50304) and x.is_contiguous() and not row['distinct']
            else:assert x.shape==(48*2047,50304) and x.is_contiguous() and row['distinct']
            return old(x,*args,**kw)
        replace(tr,'loss_fn',loss,stack)
        wrap(tr,'loss_fn','ce')
    pf=profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True,profile_memory=True)
    session['pf']=pf
    pf.start()
    if 'rec' in session:session['rec'].begin(tr.global_step+1,b,session['labels'](b),tr.global_step+1)
def after(s,c,stack,out,b,loss):
    tr=s.tr;k=tr.global_step
    prof=session['pf']
    if 'rec' in session:session['rec'].detach()
    if c['arm'] in ('all','tap'):
        with record_function('dc22/verify'):h.check.verify(tr,s.records[str(k)],b,loss)
    if 'rec' in session:
        import reference
        with record_function('dc22/canonical'):
            packet=reference.telemetry_bytes(session['telemetry'](tr,b,s.records[str(k)],loss),k,k)
            blob=session['rec'].end(packet)
            assert len(blob)==51394784
            out['canonical']=dict(pin=h.sha(blob),bytes=len(blob),match=h.sha(blob)==session['obs'])
            del blob
    tick()
    prof.stop()
    out['trace']=aggregate(prof)
    out['segments']={k:[[a.elapsed_time(z),m] for a,z,m in events] for k,events in session['events'].items()}
    out['planes']=session['rows']
    for row,flag in zip(session['rows'],session['holders']):
        row['final_adjoint_max']=float(flag)
        assert float(flag)==0
    session.clear()
