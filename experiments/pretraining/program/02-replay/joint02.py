import pickle,json,time,torch as t
from pathlib import Path as P
import panel01,observe01,causal03,state04
from check02 import raw,equal
def export(tr,v):
    tensors={}
    counters={}
    for k,p in tr.model.named_parameters():
        st=tr.optim.state[p]
        tensors['model/'+k]=p.detach()
        tensors['m1/'+k]=st['exp_avg']
        tensors['m2/'+k]=st['exp_avg_sq']
        tensors['aux/'+k]=st['step'].cuda()
        counters[k]='aux/'+k
    state=tr.trainer_state_dict()
    for k in list(state):
        if 'checkpoints' in k:state[k]=[]
    groups=tr.optim.state_dict()['param_groups']
    meta=dict(trajectory_id=v.trajectory_id,attempt=v.attempt,update=v.update,weight_step=v.weight_step,
      phase=v.phase,config='step2500-unsharded/config.yaml',packing='tokens.bin 6198',software=str(t.__version__),
      hardware=t.cuda.get_device_name(),kernels='FA2.5.9.post1 deterministic',precision='amp_bf16',
      groups=pickle.dumps(groups).hex(),counters=counters,lr=groups[0]['lr'],scheduler='lr-f64le.bin',
      scaler='disabled',rng='in trainer',cursor=tr.global_train_examples_seen_this_epoch,
      accumulation=0,trainer=pickle.dumps(state).hex())
    return tensors,meta

def resume(tr,tensors,meta):
    # Only for this process's locally authenticated writer receipts.
    with t.no_grad():
        for k,p in tr.model.named_parameters():
            p.copy_(tensors['model/'+k])
            st=tr.optim.state[p]
            for name,prefix in [('exp_avg','m1/'),('exp_avg_sq','m2/'),('step','aux/')]:
                st[name].copy_(tensors[prefix+k])
    groups=pickle.loads(bytes.fromhex(meta['groups']))
    for dst,src in zip(tr.optim.param_groups,groups):
        dst.update({k:v for k,v in src.items() if k!='params'})
    tr.load_trainer_state_dict(pickle.loads(bytes.fromhex(meta['trainer'])))

def setup(tr,root,start,mode):
    core=panel01.build((raw(P('slice.bin').read_bytes()).view(t.int16).long()&65535).view(192,2048))
    design=json.loads(P('design.json').read_text())
    order=[]
    def panel(key,lane,last,n,attn):
        order.append((key['update'],key['lane']))
        assert t.isfinite(n).all()
    def causal(meta,data):
        k=meta['update']
        assert order[-2:]==[(k,x) for x in core]
        assert all(meta['pairs'][x]==core[x]['pair'] for x in ('copy','natural'))
        t.save((meta,data),root/f'causal-{k}.pt')
    callbacks=[observe01.Observer(core,'science',sink=panel),causal03.Observer(design,core,causal)]
    if mode=='joint':
        writer=state04.Writer(root/'snap',start,stride=0)
        def capture(v):
            if v.phase=='post_update':
                k=v.update
                return writer.capture(k,*export(tr,v),requests=[k] if k==start+1 else [])
        callbacks.append(capture)
    def finish():
        if mode=='joint':
            receipts=writer.close()
            (root/'receipts.json').write_text(json.dumps(receipts))
            x,m=state04.restore(root/'snap',start+1,receipts)
            resume(tr,x,m)
            from check02 import verify,batch
            with open('records.jsonl') as records:
                for _ in range(start+1):line=next(records)
                verify(tr,json.loads(line))
                row=json.loads(next(records))
                b=batch(start+2)
                tr.global_step+=1
                tr.global_train_examples_seen_this_epoch+=96
                tr.global_train_tokens_seen+=196608
                tr.optim.clip_grads_and_collect_metrics=type(tr.optim).clip_grads_and_collect_metrics.__get__(tr.optim)
                loss=tr.train_step(b,reduce_global_loss=tr.should_log_this_step())['train/CrossEntropyLoss']
                verify(tr,row,b,loss)
            (root/'restore-ok').touch()
    return callbacks,finish
