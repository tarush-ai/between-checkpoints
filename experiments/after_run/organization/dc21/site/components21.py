"""Untimed intermediate parity. Preserve a mismatch, never reset the generator."""
import torch as t
import historical as h
import json

def check(tr,b,loss,expected):
    ck=h.check
    step=tr.global_step
    assert expected['step']==step and expected['cursor']==tr.global_train_examples_seen_this_epoch==96*step
    assert expected['tokens']==tr.global_train_tokens_seen==196608*step
    parts=ck.fields(tr,b)
    pins=[]
    for k in parts:
        row=expected
        for key in k.split('/'):row=row[key]
        pins.append(bytes.fromhex(row))
    live=t.stack(list(parts.values()))
    bad=live.ne(ck.raw(b''.join(pins)).reshape_as(live)).any(1)
    n=t.tensor([k.startswith('weights/') for k in parts],dtype=t.bool,device='cuda')
    m=t.tensor([k.startswith('moments/') for k in parts],dtype=t.bool,device='cuda')
    assert n.sum()==99 and m.sum()==297 and len(parts)==402
    assert not bad[-2:].any()
    rng=[(k,bad[i]) for i,k in enumerate(parts) if k.startswith('rng/')]
    assert len(rng)==4
    groups=json.loads(json.dumps(tr.optim.state_dict()['param_groups']))
    target=json.loads(json.dumps(expected['groups']))
    assert len(groups)==len(target)==1
    lr=groups[0].pop('lr')
    historical=target[0].pop('lr')
    ck.equal(step,'groups excluding lr',groups,target)
    pair=t.tensor([[lr,historical],[loss,expected['loss']]],dtype=t.float64,device='cuda')
    diff=pair.view(t.int64)[:,0]!=pair.view(t.int64)[:,1]
    keys=['weights','moments','lr','loss']+[k for k,v in rng]
    mismatches=t.stack([bad[n].sum(),bad[m].sum(),*diff,*[v for k,v in rng]]).long()
    return keys,mismatches

def finish(frame):
    names=frame[0][0]
    assert all(keys==names for keys,row in frame)
    x=t.stack([row for keys,row in frame])
    return dict(columns=names,mismatches=x.tolist(),steps_with_difference=(x>0).sum(0).tolist(),
                exact_all=int((x==0).all(1).sum()),exact_numerical=int((x[:,[0,1,3]]==0).all(1).sum()))
