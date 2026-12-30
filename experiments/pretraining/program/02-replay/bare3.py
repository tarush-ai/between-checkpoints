"""CUDA mask + table-LR continuation variant on staged verified inputs only."""
import argparse,time,json,sys,os
from pathlib import Path as P
from probe import ladder,Trainer,IterableDataset,deterministic,torch as t
from olmo.optim import CosWithWarmup
from contract import dispatch
from check02 import batch,digest,verify,check,native,Mismatch,raw,equal
start,stop=map(int,sys.argv[1:3])
attempt=sys.argv[3]
root=P(attempt)
root.mkdir()
clock=time.monotonic()
def log(**data):
    t.cuda.synchronize()
    with (root/'ledger.jsonl').open('a') as f:
        print(json.dumps(dict(attempt=attempt,seconds=time.monotonic()-clock,**data)),file=f)
    print('GATE02',data,flush=True)
deterministic.configure()
assert t.cuda.get_device_name() in ('NVIDIA H100','NVIDIA H100 NVL') and not t.backends.cuda.matmul.allow_tf32
rates=raw(P('lr-f64le.bin').read_bytes()).view(t.float64)
CosWithWarmup.get_lr=lambda self,initial_lr,step,max_steps:rates[step-1].item()
IterableDataset._build_and_save_global_indices=lambda self:None
ladder.find_latest_checkpoint=lambda *_:None
original=ladder.config_from_args
def config(args):
    c=original(args)
    c.save_folder=str(root.resolve())
    c.remote_save_folder=None
    c.evaluators=[]
    c.stop_at=stop
    c.data.num_workers=0
    c.data.paths=[str(P('tokens.bin').resolve())]
    return c
ladder.config_from_args=config
def run(tr):
    deterministic.attach(tr,strict=True)
    assert tr.global_step==start and tr.max_steps==29032
    cb=[]
    if len(sys.argv)>4:
        from observe3 import setup
        cb,finish=setup(tr,root,start,sys.argv[4])
    def emit(k,phase,b=None):dispatch(cb,attempt,k,phase,tr.model,tr.optim,b)
    with open('records.jsonl') as records:
        for _ in range(start):line=next(records)
        row=json.loads(line)
        native(tr,start)
        verify(tr,row)
        log(step=start,native=True,record=True)
        emit(start,'anchor')
        clip=tr.optim.clip_grads_and_collect_metrics
        def before_clip(*args,**kwargs):
            emit(k,'post_backward',b)
            return clip(*args,**kwargs)
        tr.optim.clip_grads_and_collect_metrics=before_clip
        for k in range(start+1,stop+1):
            row=json.loads(next(records))
            b=batch(k)
            inputs=dict(input=digest(b['input_ids']),mask=digest(b['instance_mask']))
            check(k,inputs,row)
            if k==start+1:
                try:check(k,inputs,dict(row,input='00'*32))
                except Mismatch as exc:
                    assert exc.args[:2]==(k,'input')
                    log(step=k,altered_rejected=True)
                else:raise RuntimeError('fail-open')
            tr.global_step+=1
            tr.global_train_examples_seen_this_epoch+=96
            tr.global_train_tokens_seen+=196608
            emit(k,'pre_forward',b)
            loss=tr.train_step(b,reduce_global_loss=tr.should_log_this_step())['train/CrossEntropyLoss']
            emit(k,'post_update',b)
            log(step=k,loss_actual=loss,loss_expected=row['loss'],lr_actual=tr.optim.param_groups[0]['lr'],
                lr_expected=row['groups'][0]['lr'])
            try:
                if k==295:native(tr,k)
                verify(tr,row,b,loss)
            except Mismatch:
                from check02 import fields
                actual={key:bytes(val.tolist()).hex() for key,val in fields(tr,b).items()}
                t.save(dict(model=tr.model.state_dict(),optimizer=tr.optim.state_dict(),
                    trainer=tr.trainer_state_dict(),batch=b,expected=row,actual=actual),root/'failure.pt')
                raise
            log(step=k,record=True,native=k==295,loss=loss)
    if cb:finish()
    log(step=stop,complete=True)
Trainer.fit=run
try:
    ladder.train_cmd(argparse.Namespace(name='dolma17',model='60M',length='5xC',seed=6198,s3=False,wandb=False,
        load_path=str(P(f'step{start}-unsharded').resolve()),stop_at=None,epoch=None,eval_on_load=False,
        save_overwrite=False,data='dolma17'))
except BaseException as exc:
    log(error=str(exc) if isinstance(exc,Mismatch) else str(exc)[:1000])
    raise
