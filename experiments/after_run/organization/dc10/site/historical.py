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

def snapshot(k):
    assert k in dates
    s=doc("state"+str(k))
    data=bytearray(raw("snap"+str(k)))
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

def archival():
    wire=doc("wire")["update"]
    buf=t.frombuffer(bytearray(raw("observation")),dtype=t.uint8).cuda()
    def read(k,dtype=t.float32):
        spec=wire[k]
        j=spec["offset"]
        return buf[j:j+spec["bytes"]].view(dtype).view(spec["shape"])
    return dict(E=read("E"),A2=read("A2"),CE=read("CE"),M=read("M",t.uint8).bool(),
                clip=read("T512",t.uint8).flatten()[:256].view(t.float64)[:7])

def boot(argv):
    from probe import ladder,Trainer,IterableDataset,deterministic
    from olmo.optim import CosWithWarmup
    import device,check02,joint02,native,refsite,pytest,argparse
    global ref,check,joint,taps
    ref,check,joint,taps=refsite,check02,joint02,native
    device.runtime()
    deterministic.configure()
    rates=check.raw(Path("lr-f64le.bin").read_bytes()).view(t.float64)
    old=CosWithWarmup.get_lr
    CosWithWarmup.get_lr=lambda self,initial_lr,step,max_steps: rates[step-1].item() if step else old(self,initial_lr,step,max_steps)
    IterableDataset._build_and_save_global_indices=lambda self:None
    ladder.find_latest_checkpoint=lambda *_:None
    original=ladder.config_from_args
    def settings(args):
        c=original(args)
        c.save_folder=str(Path("training").resolve())
        c.remote_save_folder=None
        c.evaluators=[]
        c.stop_at=max(5001,dates[-1])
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
        global S
        assert tr.global_step==5000 and tr.max_steps==29032
        deterministic.attach(tr,strict=True)
        records=doc("records")
        check.verify(tr,records["5000"])
        root,meta=snapshot(dates[0])
        assert len(root)==396
        tr.optim.zero_grad(set_to_none=True)
        joint.resume(tr,root,meta)
        tr.model.train()
        check.verify(tr,records[str(dates[0])])
        s=SimpleNamespace(tr=tr,root=root,meta=meta,parent=ref.state(tr),records=records,
                          seq=0,arch=archival(),roothash=digest([ref.envelope(root),digest(meta)]))
        s.native=ref.environment()
        S=s
        print("B_ROOT",s.parent,s.roothash,dates,flush=True)
        import population10
        population10.validate(argv[0],s)
        code=0
        ran.append(int(code))
        assert code==0 and ref.state(tr)==s.parent
    Trainer.fit=fit
    ladder.train_cmd(argparse.Namespace(name="dolma17",model="60M",length="5xC",seed=6198,
        s3=False,wandb=False,load_path=str(Path("step5000-unsharded").absolute()),stop_at=None,epoch=None,
        eval_on_load=False,save_overwrite=False,data="dolma17"))
    assert ran==[0]

def data(k):
    assert dates[0]<k<=dates[-1]
    batch=check.batch(k)
    check.check(k,dict(input=check.digest(batch["input_ids"]),mask=check.digest(batch["instance_mask"])),S.records[str(k)])
    pred=batch["instance_mask"][:,None] & (t.arange(2048,device=DEV)<2047)
    if k==dates[0]+1:assert t.equal(pred,S.arch["M"])
    return batch,pred

def doc_from_path(path):return json.loads(Path(path).read_bytes())
