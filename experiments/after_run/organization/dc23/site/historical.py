"""Read hash-checked files from the input descriptor map."""
import os,sys,hashlib,math,json,time,contextlib,io
from pathlib import Path
import torch as t
from experiments.after_run.organization.dc_v1.learning import restore
from experiments.after_run.organization.dc_v1.integration import bindings as b
from types import SimpleNamespace

sha=lambda x:hashlib.sha256(x).hexdigest()
digest=b.digest
DEV="cuda:0"

def raw(key):
    f,pin=inputs[key]
    h=pin if isinstance(pin,str) else pin["sha256"]
    n=os.fstat(f).st_size
    assert n<=2_000_000_000
    data=os.pread(f,n,0)
    assert len(data)==n and sha(data)==h
    return data
def doc(key):return json.loads(raw(key))

def snapshot(k,source=None):
    assert k in dates
    s=doc("state"+str(k))
    data=bytearray(raw("snap"+str(k))) if source is None else source
    assert s["sha256"]==inputs["snap"+str(k)][1]["sha256"] and s["meta"]["update"]==k
    gpu=t.frombuffer(data,dtype=t.uint8).cuda()
    off=0
    out={}
    for name,kind,shape,size in s["layout"]:
        if name.startswith(("model/","m1/","m2/","aux/")):
            assert kind in ("float32","int32","float64","int64") and name not in out
            assert size==math.prod(shape)*(8 if kind.endswith("64") else 4)
            out[name]=gpu[off:off+size].view(getattr(t,kind)).view(shape)
        off+=size
    assert (off+31)//32*32==len(gpu)==s["bytes"]
    assert sum(k.startswith("model/") for k in out)==99 and (len(out)==396)==(s["tier"]=="full")
    return out,s["meta"]


def boot(item):
    from probe import ladder,Trainer,IterableDataset,deterministic
    from olmo.optim import CosWithWarmup
    import device,check02,joint02,native,refsite,pytest,argparse,flash_attn,triton
    from functools import partial
    import lab22
    global ref,check,joint
    ref,check,joint=refsite,check02,joint02
    strict=item['line']=='D'
    init=item['line']=='W0'
    assert flash_attn.__version__=='2.5.9.post1' and triton.__version__=='2.3.1'
    assert t.__version__.split('+')[0]=='2.3.1' and t.version.cuda=='12.1'
    if strict:
        device.runtime()
        deterministic.configure()
        rates=check.raw(Path("lr-f64le.bin").read_bytes()).view(t.float64)
        old=CosWithWarmup.get_lr
        CosWithWarmup.get_lr=lambda self,initial_lr,step,max_steps: rates[step-1].item() if step else old(self,initial_lr,step,max_steps)
    else:
        assert not t.are_deterministic_algorithms_enabled() and ('CUBLAS_WORKSPACE_CONFIG' in os.environ)==item['workspace']
    IterableDataset._build_and_save_global_indices=lambda self:None
    ladder.find_latest_checkpoint=lambda *_:None
    original=ladder.config_from_args
    def settings(args):
        c=original(args)
        assert c.seed==6198 and c.data.num_workers==32 and c.data.prefetch_factor==8
        assert c.fused_loss and c.global_train_batch_size==96 and c.device_train_microbatch_size==48
        c.save_folder=str(Path("training").resolve())
        c.remote_save_folder=None
        c.evaluators=[]
        c.stop_at=1 if init else max(5001,dates[-1])
        c.data.num_workers=0
        c.data.paths=[str(Path("tokens.bin").absolute())]
        return c
    ladder.config_from_args=settings
    prior=Trainer.load_trainer_state_dict
    def isolated(tr,sd):
        return prior(tr,{n:[] if "checkpoints" in n else v for n,v in sd.items()})
    Trainer.load_trainer_state_dict=isolated
    ran=[]
    def fit(tr):
        assert tr.max_steps==29032
        if init:
            assert tr.global_step==0
            ran.append(lab22.genesis(tr,item))
            return
        assert tr.global_step==5000
        if strict:deterministic.attach(tr,strict=True)
        if item['line']=='F':
            for block in tr.model.transformer.blocks:
                block.flash_attn_func=partial(block.flash_attn_func,deterministic=True)
        records=doc("records")
        if strict:check.verify(tr,records["5000"])
        root,meta=snapshot(dates[0])
        assert len(root)==396
        tr.optim.zero_grad(set_to_none=True)
        joint.resume(tr,root,meta)
        tr.model.train()
        # The native resume recomputes scheduler LR. Capture a one-ulp exception
        # before restoring the literal starting group. Never override an update.
        before=tr.optim.param_groups[0]['lr']
        if not strict:
            assert len(tr.optim.param_groups)==1 and abs(meta['lr']-before)<1e-15
            tr.optim.param_groups[0]['lr']=meta['lr']
        check.verify(tr,records[str(dates[0])])
        s=SimpleNamespace(tr=tr,root=root,meta=meta,parent=ref.state(tr),records=records,
            loaded_lr=before,native=ref.environment() if strict else os.environ['DC_NATIVE_SHA'])
        if 'arms' in item:
            import gc
            group=[]
            for arm in item['arms']:
                ref.restore_parent(s)
                gc.collect()
                t.cuda.synchronize()
                t.cuda.empty_cache()
                check.verify(tr,records[str(dates[0])])
                group.append(lab22.run(s,arm))
                assert group[-1]['component_test']['exact_all']==arm['steps']
            ran.append(dict(item=item,group=group))
        else:ran.append(lab22.run(s,item))
        ref.restore_parent(s) if strict else None
    Trainer.fit=fit
    ladder.train_cmd(argparse.Namespace(name="dolma17",model="60M",length="5xC",seed=6198,
        s3=False,wandb=False,load_path=None if init else str(Path("step5000-unsharded").absolute()),stop_at=None,epoch=None,
        eval_on_load=False,save_overwrite=False,data="dolma17"))
    assert len(ran)==1
    return ran[0]
