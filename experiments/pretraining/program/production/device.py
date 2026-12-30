"""Device framing, native taps and bounded deterministic worker. No account operations."""
import argparse,inspect,json,os,subprocess,sys,time
from pathlib import Path
from v3 import canonical,sha,fields,encode,require,SCHEMA,END

WINDOWS={(0,0),(0,1),(0,12),(0,19),(285,295),(2500,2502),(2500,2628),(2500,3000),
         (2500,2520),(2500,2522),(2500,2640),(5000,5001),(15010,15011),(29042,29052),(29052,29052)}
def runtime():
    require(__debug__ and sys.version_info[:3]==(3,10,14),'Python version or assertions')
    for name,value in dict(CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='1',OLMO_TASK='model',LOG_FILTER_TYPE='local_rank0_only').items():
        require(os.getenv(name)==value,name)
    import torch as t,flash_attn,triton
    require(t.cuda.is_available() and t.cuda.device_count()==1 and t.cuda.get_device_name()=='NVIDIA H100 NVL'
            and t.cuda.get_device_properties(0).multi_processor_count==132 and t.__version__.split('+')[0]=='2.3.1'
            and t.version.cuda=='12.1' and t.backends.cudnn.version()==8902 and t.cuda.nccl.version()==(2,20,5)
            and triton.__version__=='2.3.1' and flash_attn.__version__=='2.5.9.post1','runtime')
    hw=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version,memory.total,power.limit,mig.mode.current',
                                '--format=csv,noheader,nounits'],text=True).strip().split(', ')
    require(hw[0] and hw[1]=='95830' and float(hw[2])==400 and hw[3]=='Disabled','hardware')
    return hw

def validate(parts,k,data):
    import torch as t
    from check02 import raw,batch,digest
    from streams import draw_once,slots
    table=fields(k)
    def get(n):
        f=table[n]
        dtype=dict(f32=t.float32,u32=t.int32,i64=t.int64,bool8=t.uint8,bytes=t.uint8)[f['dtype']]
        return raw(parts[n]).view(dtype).reshape(f['shape'])
    checks=[]
    if k:
        mask=get('M')
        b=batch(k)
        checks.extend([(mask<=1).all(),(mask[:,-1]==0).all(),(mask[:,:-1]==b['instance_mask'][:,None]).all()])
        mask=mask.bool()
        r=t.arange(96,device='cuda')+96*(k-1)
        checks.append((slots(draw_once(mask,k),1,r*2048,r,b['input_ids'])==get('slots')).all())
        checks.extend([(get('CE')[~mask[:,:-1]]==0).all(),(get('E')[~mask.any(1)]==0).all()])
        require(bytes(digest(mask).tolist()).hex()==data['mask'] and bytes(digest(b['input_ids']).tolist()).hex()==data['tokens'],'mask pins')
        arg=get('arg')
        checks.append(((arg>=0)&(arg<262144)&((arg&131071)<98304)).all())
        a=get('T512')
        s=a[:256].view(t.float64)
        c=a[256:384].view(t.int32)
        valid=((c[7]>>t.arange(32,device='cuda'))&1).bool()
        checks.extend([s.isfinite().all(),(s[~valid]==0).all(),(c[:2]==mask.view(2,-1).sum(1)).all(),
                       (c[2:7]==c.new_tensor([196608,2047,4,99,1])).all(),(c[8:]==0).all(),
                       (c[7]|(1<<11)|(1<<12)|(1<<15))==2147483647,(a[384:483]==31).all(),(a[483:]==0).all()])
    for n,f in table.items():
        if f['dtype']!='f32': continue
        a=get(n)
        if n=='F':
            checks.extend([a[mask.any(1)].isfinite().all(),(a.view(t.int32)[~mask.any(1)]==0x7fc00000).all()])
        elif n=='alignment':
            checks.append((a.isfinite()|(a.view(t.int32)==0x7fc00000)).all())
        else: checks.append(a.isfinite().all())
    require(t.stack(checks).all(),'device readback')

def wire(k,binding,mode,parts,info):
    import torch as t
    from reader import decode
    table=fields(k)
    chunks=[]
    for name,a in parts.items():
        f=table[name]
        require(a.is_cuda and list(a.shape)==f['shape'] and a.dtype==dict(f32=t.float32,u32=t.int32,i64=t.int64,
                bool8=t.bool,bytes=t.uint8)[f['dtype']],name)
        chunks.append(a.contiguous().view(t.uint8).flatten())
    gpu=t.cat(chunks)
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        host=t.empty_like(gpu,device='cpu',pin_memory=True)
        host.copy_(gpu,non_blocking=True)
        require(t.equal(gpu,host.cuda(non_blocking=True)),'staging')
    view=memoryview(host.numpy())
    pos=0
    payload={}
    for name in parts:
        n=table[name]['bytes']
        payload[name]=view[pos:pos+n]
        pos+=n
    blob=encode(k,binding,mode,payload,info)
    decode(blob,k,binding,mode)
    return blob

class Recorder:
    def __init__(self,tr,panel,mode,bind,mark):
        self.tr,self.panel,self.mode,self.bind,self.mark=tr,panel,mode,bind,mark
        self.hooks=[]
        self.taps=None
    def begin(self,k,b,mask,attempt):
        import streams
        from native import Taps
        require(k==attempt and not self.hooks,'draw')
        self.k,self.mask,self.ids=k,mask.clone(),b['input_ids'].clone()
        self.draw=streams.draw_once(self.mask,k)
        self.native=streams.Native(self.draw,1)
        self.taps=Taps(self.tr,self.mask,self.native,self.mark)
        self.taps.audit=self.audit and k==self.first
        self.taps.arm()
    def detach(self):
        if self.taps: self.taps.close()
    def end(self,telemetry):
        import torch as t,streams
        from reader import doc
        info,_=doc(telemetry)
        p=self.taps.result()
        self.confirmations=self.taps.confirmations
        self.taps=None
        self.mark('diagnostics')
        r=t.arange(96,device='cuda')+(self.k-1)*96
        f=self.native.result()
        values=f['F'][:,0].contiguous()
        values.view(t.int32).masked_fill_(~self.mask.any(1)[:,None,None],0x7fc00000)
        p.update(self.panel.acquire(self.mode,mark=self.mark))
        p.update(F=values,M=self.mask,slots=streams.slots(self.draw,1,r*2048,r,self.ids),
                 legacy=t.cat([f['summary'].flatten(),p['legacy']]))
        if self.confirmations:
            import native
            native.draw(self.mask,self.k,p['slots'],self.ids)
            self.confirmations['controls']=native.controls()
        counts=p['T512'][256:384].view(t.int32)
        numbers=p['T512'][:256].view(t.float64)
        self.metrics=dict(targets=int(counts[0]+counts[1]),valid=int(self.mask.any(1).sum()),
                   support=64,response=float(p['natural'].mean()),deletion=float(p['natural_edit'][0,:,1].mean()),
                   E=float(p['E'].abs().amax()),clip=float(numbers[6]),movement=float(numbers[14]))
        self.mark('serialization')
        return wire(self.k,self.bind,self.mode,p,info)

def ladder_run(start,stop,fit,bootstrap=None,archive=None):
    require((start,stop) in WINDOWS,'disposable window')
    runtime()
    from probe import ladder,Trainer,IterableDataset,deterministic,torch as t
    from check02 import raw
    from olmo.optim import CosWithWarmup
    from origin import pin_native
    require(bootstrap is not None,'authenticated dependencies')
    bootstrap()
    deterministic.configure()
    require(not t.backends.cuda.matmul.allow_tf32,'TF32')
    rates=raw(Path('lr-f64le.bin').read_bytes()).view(t.float64)
    require(rates.numel()>=stop,'LR')
    initial_rate=CosWithWarmup.get_lr
    def schedule(self,initial_lr,step,max_steps):
        require(0<=step<=rates.numel(),'LR index')
        return rates[step-1].item() if step else initial_rate(self,initial_lr,0,max_steps)
    CosWithWarmup.get_lr=schedule
    if start==0:
        from origin import compare
        reload_checkpoint=Trainer.restore_checkpoint
        def checkpoint(tr,*args,**kwargs):
            require(tr.global_step==0 and not hasattr(tr,'reference_initial'),'duplicate initialization')
            pins=compare(tr,0,archive)
            before=sha(canonical(tr.optim.state_dict()['param_groups']))
            tr.reference_initial=dict(pins=pins,before=before)
            return reload_checkpoint(tr,*args,**kwargs)
        Trainer.restore_checkpoint=checkpoint
    IterableDataset._build_and_save_global_indices=lambda self:None
    ladder.find_latest_checkpoint=lambda *_:None
    original=ladder.config_from_args
    def config(args):
        c=original(args)
        c.save_folder=str(Path('training').resolve())
        c.remote_save_folder=None
        c.evaluators=[]
        c.stop_at=stop or 1
        c.data.num_workers=0
        c.data.paths=[str(Path('tokens.bin').resolve())]
        return c
    ladder.config_from_args=config
    original_load=Trainer.load_trainer_state_dict
    def isolated(self,state_dict):
        state=dict(state_dict)
        for key in ('checkpoints','unsharded_checkpoints','ephemeral_checkpoints'):
            if key in state:
                require(isinstance(state[key],(tuple,list)),'unexpected path')
                state[key]=[]
        return original_load(self,state)
    Trainer.load_trainer_state_dict=isolated
    result=[]
    def bounded(tr):
        require(not result and tr.global_step==start and tr.max_steps==max(29032,start),'anchor')
        deterministic.attach(tr,strict=True)
        result.append(fit(tr))
        require(start<=tr.global_step<=stop,'limit')
    Trainer.fit=bounded
    ladder.train_cmd(argparse.Namespace(name='dolma17',model='60M',length='5xC',seed=6198,
        s3=False,wandb=False,load_path=str(Path(f'step{start}-unsharded').resolve()) if start else None,
        stop_at=None,epoch=None,eval_on_load=False,save_overwrite=False,data='dolma17'))
    value,=result
    return value


def run(job,authority,transport):
    """Single disposable isolated process with injected authenticated controller RPC."""
    import torch as t
    from custody import check,INDEX
    from origin import compare,NATIVE,pin_native
    from trajectory import History
    from reference import accepted_step,snapshot
    from escrow import identity,SHAPE
    from live13 import observers,Local
    from spool import Spool
    from check02 import verify,batch,check as match,digest
    start,stop,arm=job['start'],job['stop'],job['arm']
    bare=arm=='Bare'
    require((start,stop) in WINDOWS and arm in ('P3','P5','Bare'),'scope')
    require(not bare or (start,stop) in ((285,295),(2500,2502),(2500,2628)),'bare window')
    require(authority.admit(job) is True,'start rejected')
    check(Path('verified.json'),INDEX)
    archive={k:dict(size=n,sha256=h) for k,(n,h) in json.loads(Path('verified.json').read_bytes()).items()}
    def bootstrap():
        for name in ('tokens.bin','order.npy','manifest.json','out/Reference/records.jsonl'):
            check(Path(Path(name).name),archive[name]['sha256'])
        for k in NATIVE:
            if start<=k<=stop: pin_native(k,archive)
        for name,pin in job['members'].items(): check(Path(name),pin)
    def fit(tr):
        from instrument import load,Panel
        rows={}
        with open('records.jsonl','rb') as stream:
            for k in range(1,stop+1):
                raw=next(stream)
                if k>=start:
                    rows[k]=json.loads(raw)
                    require(rows[k]['step']==k,'records')
        pins=compare(tr,start,archive)
        if start: verify(tr,rows[start])
        else:
            require('after' in tr.reference_initial,'missing mandatory restore')
            authority.event(dict(zero=True,before=tr.reference_initial['before'],after=tr.reference_initial['after'],
                                 lr=tr.optim.param_groups[0]['lr'],initial_lr=tr.optim.param_groups[0]['initial_lr']))
            rows[0]=dict(step=0,native=pins)
        history=History(tr,archive,authority.event)
        labels_pin=sha(inspect.getsource(type(tr).get_labels).encode())
        require(labels_pin==job['labels'],'labels')
        labels,telemetry=observers({k:k for k in rows},tr.get_labels,-100,labels_pin)
        marks=[]
        def mark(name):
            ev=t.cuda.Event(enable_timing=True)
            ev.record()
            marks.append((name,ev))
        root=Path('spool')
        if not bare:
            material=load(Path('recovered'),Path('input'))
            panel=Panel(tr,material)
            witness=panel.witness
            bound=dict(shape=SHAPE,policy='R20',layout='X32sites',score='binding-v2',panel=witness['panel'],
                       training=sha(canonical([INDEX,labels_pin,job['members']['lr-f64le.bin']])),
                       runtime=job['runtime'],schema=sha(canonical([arm,SCHEMA,witness])),
                       attempt=sha(canonical(['logical',6198,arm])))
            # Legacy snapshot adapter uses its original identity schema. Outer v3 owns tiers.
            bind=identity(bound)
            tr.reference_driver=job['driver']
            require(authority.bind(bind,witness) is True,'binding')
            save=snapshot(tr,bound)
            if job.get('audit'): panel.acquire(arm,audit=True)
            rec=Recorder(tr,panel,arm,bind,mark)
            rec.audit=job.get('audit',False)
            rec.first=start+1
            box=Spool(root,job['run'],bind,start if start else -1,job['parent'],save,authority,transport,rows,start,job['retain'])
            rec.checks=history
        output=[]
        t.cuda.synchronize()
        t.cuda.reset_peak_memory_stats()
        begin=time.monotonic()
        try:
            if not start:
                box.begin(0)
                packet=wire(0,bind,arm,panel.acquire(arm),None)
                box.accepted(0,sha(canonical(rows[0])),packet)
                box.drain()
            for k in range(start+1,stop+1):
                authority.permit()
                marks.clear()
                before=time.monotonic()
                mark('start')
                if bare:
                    b=batch(k)
                    match(k,dict(input=digest(b['input_ids']),mask=digest(b['instance_mask'])),rows[k])
                    tr.global_step+=1
                    tr.global_train_examples_seen_this_epoch+=96
                    tr.global_train_tokens_seen+=196608
                    mark('input')
                    loss=tr.train_step(b,reduce_global_loss=tr.should_log_this_step())['train/CrossEntropyLoss']
                    mark('trainer')
                    verify(tr,rows[k],b,loss)
                    if k in NATIVE: compare(tr,k,archive)
                else:
                    loss=accepted_step(box,rec,tr,rows[k],labels,telemetry,k)
                    history.flush()
                mark('accepted')
                marks[-1][1].synchronize()
                output.append(dict(step=k,loss=float(loss),begin=before,end=time.monotonic(),lr=tr.optim.param_groups[0]['lr'],
                    milliseconds={name:a.elapsed_time(b) for (_,a),(name,b) in zip(marks,marks[1:])},
                    peak=t.cuda.max_memory_allocated(),reserved=t.cuda.max_memory_reserved()))
                if not bare:output[-1]['shared']=rec.shared
                if not bare:
                    output[-1]['confirmation']=rec.confirmations
                    output[-1]['metrics']=dict(rec.metrics,slots=box.trace[k]['slots'],bytes=box.owed,
                        tokens_s=196608/(output[-1]['end']-before),memory=t.cuda.memory_allocated())
                authority.event(output[-1])
            end=time.monotonic()
            if not bare:
                box.drain()
            return dict(rows=output,elapsed=time.monotonic()-begin,active=end-begin,
                        trace={} if bare else box.trace)
        except BaseException as exc:
            if not bare and not box.stopped: box.invalidate(exc)
            raise
        finally:
            if not bare: box.close()
    return ladder_run(start,stop,fit,bootstrap,archive)


def pressure(rows,slots,capacity):
    """CUDA only. Include offers blocked before admission."""
    from limits import vec
    import torch as t
    require(len(rows)>=480 and all(r['journal'] and r['readback'] for r in rows),'coverage')
    step,due,n,admit,verify,ack,free=[vec([r[key] for r in rows]) for key in
                                   ('step','due','size','admit','verified','ack','free')]
    require((step.diff()==1).all() and (due.diff()>=0).all() and (admit>=due).all() and
            (verify>=admit).all() and (ack>=verify).all() and (free>=ack).all(),'timing')
    done=ack.cummax(0).values
    ix=t.arange(len(rows),device='cuda')
    prior=ix[None,:]<ix[:,None]
    debt=prior&(done[None,:]>due[:,None])
    virtual=debt|(ix[:,None]==ix[None,:])
    future=prior.T&(due[None,:]<due[:,None]+10)
    physical=(admit[None,:]<=admit[:,None])&(free[None,:]>admit[:,None])
    pre=(debt.double()@n)[step%120==0]
    require(len(pre)>=4,'full boundaries')
    mean=n.mean()
    overload=((pre.diff()>0).unfold(0,3,1).all(1)&(pre[3:]>=mean)).any()
    def peaks(mask): return t.stack([mask.sum(1),mask.double()@n])
    v,f,p=map(peaks,(virtual,future,physical))
    required=v.amax(1)+f.amax(1)
    return dict(pre=pre.tolist(),peak=v.amax(1).tolist(),physical=p.amax(1).tolist(),paired=(v+f).amax(1).tolist(),
                required=required.tolist(),reserve=bool((required<=vec([slots,capacity])).all()),
                stable=bool(~overload and pre[-1]<=pre[0]+mean and (admit-due).max()<=.1),
                wait=(admit-due).max().item(),gbps=(8*n.sum()/(done[-1]-due[0])/1e9).item())

