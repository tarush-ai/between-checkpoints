"""S07 all fields, comparison timing, injected receipt error and exact recovery."""
import torch as t
from bench21 import tick
import historical as h
from lab22 import advance
from metrics18 import T
def run(s,c,out):
    tr=s.tr
    assert c['steps']==8 and c['parent']==11520 and c['arm']=='group'
    from bench21 import decode
    times=[];commits=[];correct=[];failure=[];ready=[];replayed=[]
    def validate(b,record,loss):
        parts=h.check.fields(tr,b)
        expected=[]
        for k in parts:
            x=record
            for name in k.split('/'):x=x[name]
            expected.append(bytes.fromhex(x))
        live=t.stack(list(parts.values()))
        cmp=h.check.raw(b''.join(expected)).view_as(live)
        for k,v in dict(step=tr.global_step,cursor=tr.global_train_examples_seen_this_epoch,
          tokens=tr.global_train_tokens_seen,groups=tr.optim.state_dict()['param_groups'],loss=loss).items():
            h.check.equal(tr.global_step,k,v,record[k])
        assert len(parts)==402
        return live,cmp
    for pass_id in (0,1):
        if pass_id==1:
            h.ref.restore_parent(s)
            assert h.ref.state(tr)==s.parent
        for j in range(4):
            k=c['parent']+1+j
            b=decode(k)
            r=s.records[str(k)]
            m=advance(tr,b)
            loss=m['train/CrossEntropyLoss']
            a=tick()
            h.check.verify(tr,r,b,loss)
            z=tick()
            actual,ref=validate(b,r,loss)
            ok=(actual==ref).all()
            correct.append(ok)
            # Keep immediate decision live. The grouped path sees a different private receipt copy.
            other=ref.clone()
            if j==1 and pass_id==0:other[204,2]^=1
            failed=(actual!=other).any()
            failure.append(failed)
            immediate=bool(failed)
            assert immediate==(pass_id==0 and j==1)
            if immediate:ready.append(k)
            times.append([k,pass_id,z-a,tick()-z])
            (commits if not pass_id else replayed).append(h.ref.state(tr))
        assert t.stack(correct).all()
        bad=t.stack(failure).nonzero().view(-1).tolist()
        assert bad==[1]
    assert commits==replayed and ready==[11522]
    out.update(grouped=dict(times=times,matched=commits==replayed,immediate=ready,grouped_end=11524,bad=bad,rollback=4),
        endpoint=h.ref.state(tr),peak=t.cuda.max_memory_allocated(),reserved=t.cuda.max_memory_reserved())

