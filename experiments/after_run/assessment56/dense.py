"""Independent bounded replay. No change to release code, no checkpoint publication."""
from common import *
import argparse
from probe import ladder,Trainer,IterableDataset,deterministic
from olmo.optim import CosWithWarmup
from check02 import verify,check,batch,digest,raw
from joint02 import resume
import device
device.runtime()
deterministic.configure()
rates=raw(Path('lr-f64le.bin').read_bytes()).view(t.float64)
oldlr=CosWithWarmup.get_lr
CosWithWarmup.get_lr=lambda self,initial_lr,step,max_steps:rates[step-1].item() if step else oldlr(self,initial_lr,step,max_steps)
IterableDataset._build_and_save_global_indices=lambda self:None
ladder.find_latest_checkpoint=lambda *_:None
config=ladder.config_from_args
def settings(args):
    c=config(args)
    c.save_folder=str(Path('training').resolve());c.remote_save_folder=None
    c.evaluators=[];c.stop_at=28820;c.data.num_workers=0
    c.data.paths=[str(Path('tokens.bin').resolve())]
    return c
ladder.config_from_args=settings
old=Trainer.load_trainer_state_dict
def local(tr,sd):
    state=dict(sd)
    for n in list(state):
        if 'checkpoints' in n:state[n]=[]
    return old(tr,state)
Trainer.load_trainer_state_dict=local
refs=json.loads(Path('refs.json').read_bytes())
out={}
def run(tr):
    deterministic.attach(tr,strict=True)
    assert tr.global_step==5000 and tr.max_steps==29032
    verify(tr,refs['5000']);sync()
    out['boot_s']=clock()-beg
    from window import Observer
    observer=Observer()
    for start,end in M['prefixes']:
        log('begin',start)
        if start!=5000:
            a=clock()
            tensors,meta,st=snap(start)
            assert meta['cursor']==96*start and meta['accumulation']==0
            resume(tr,tensors,meta);sync()
            del tensors
            st['restore']=clock()-a
        else:st={}
        verify(tr,refs[str(start)])
        sync()
        steps=[]
        observer.prepare(tr,start)
        span=clock()
        for k in range(start+1,end+1):
            a=clock()
            row=refs[str(k)]
            b=batch(k)
            check(k,dict(input=digest(b['input_ids']),mask=digest(b['instance_mask'])),row)
            sync();f=clock()
            tr.global_step+=1
            tr.global_train_examples_seen_this_epoch+=96
            tr.global_train_tokens_seen+=196608
            assert tr.global_step==k
            loss=tr.train_step(b,reduce_global_loss=tr.should_log_this_step())['train/CrossEntropyLoss']
            sync();g=clock()
            verify(tr,row,b,loss);sync();z=clock()
            if k%20==0:
                direct=snap(k)[0]
                assert all(t.equal(p.detach(),direct['model/'+name]) for name,p in tr.model.named_parameters())
                del direct
                log("direct",k)
            observer.call(tr,k)
        out[start]=observer.complete(start,end)
        out[start].update(wall=clock()-span,verified=end-start)
        log('verified',start,end)
Trainer.fit=run
ladder.train_cmd(argparse.Namespace(name='dolma17',model='60M',length='5xC',seed=6198,s3=False,wandb=False,
    load_path=str(Path('step5000-unsharded').resolve()),stop_at=None,epoch=None,eval_on_load=False,save_overwrite=False,data='dolma17'))
assert len(out)==1+len(M['prefixes'])
out.update(wall_s=clock()-beg,peak_bytes=t.cuda.max_memory_allocated())
save(**{'dense.json':out})