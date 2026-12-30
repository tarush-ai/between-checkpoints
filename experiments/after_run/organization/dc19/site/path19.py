"""Per-call boundaries and digest scheduling on identical native steps."""
import torch as t,time,contextlib,json
from bench18 import tick,advance
from metrics18 import T,summary
import historical as h

def localtimes(tr,stack):
    spans={}
    def wrap(obj,n,label):
        if not hasattr(obj,n):return
        old=getattr(obj,n)
        def call(*args,**kw):
            a=t.cuda.Event(enable_timing=True);b=t.cuda.Event(enable_timing=True)
            a.record()
            z=old(*args,**kw)
            b.record()
            spans.setdefault(label,[]).append((a,b))
            return z
        setattr(obj,n,call)
        stack.callback(setattr,obj,n,old)
    for block in tr.model.transformer.blocks:
        for n in ('att_proj','attn_out','ff_proj','ff_out','act','attn_norm','ff_norm'):
            wrap(getattr(block,n),'forward',n)
        wrap(block,'attention','attention_inclusive')
    wrap(tr.model.transformer.ff_out,'forward','head')
    wrap(tr,'loss_fn','ce')
    wrap(tr.optim,'step','optimizer')
    wrap(tr.optim,'clip_grads_and_collect_metrics','clip')
    return spans

def group(tr,b,loss,row,pending):
    # Hash every live state immediately. Delay only the equality decision.
    parts=h.check.fields(tr,b)
    refs=[]
    for n in parts:
        x=row
        for key in n.split('/'):x=x[key]
        refs.append(bytes.fromhex(x))
    gpu=t.stack(list(parts.values()))
    diff=(gpu!=h.check.raw(b''.join(refs)).view_as(gpu)).any()
    assert len(parts)==sum(len(row[k]) for k in ('weights','rng'))+sum(map(len,row['moments'].values()))+2
    for key,x in dict(step=tr.global_step,cursor=tr.global_train_examples_seen_this_epoch,
            tokens=tr.global_train_tokens_seen,groups=tr.optim.state_dict()['param_groups'],loss=loss).items():
        h.check.equal(tr.global_step,key,x,row[key])
    pending.append(diff)
    if len(pending)==4:
        assert not t.stack(pending).any()
        pending.clear()
    return gpu

def graphs(tr):
    # Do not capture a training operation or change any parameter.
    gs=[p.grad.detach() for p in tr.model.parameters() if p.grad is not None]
    if not gs:gs=[p.detach() for p in tr.model.parameters()]
    def norms():return t.stack([a.norm() for a in gs])
    v=norms()
    times={}
    def run(name,fn):
        tic=tick()
        for _ in range(20):x=fn()
        dt=tick()-tic
        times[name]=dt
        return x
    assert t.equal(T(run('scalar',lambda:[a.item() for a in v])).float(),v)
    assert t.equal(T(run('batch',lambda:v.tolist())).float(),v)
    eager=run('norm',norms)
    stream=t.cuda.Stream()
    with t.cuda.stream(stream):
        for _ in range(3):norms()
    tic=tick()
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=stream):out=norms()
    times['setup']=tick()-tic
    run('graph',graph.replay)
    assert t.equal(eager,out)
    return dict(times_20_s=times,count=len(gs),gradient=any(p.grad is not None for p in tr.model.parameters()))
def measure(s,cfg,meta):
    tr=s.tr
    rows=[];calls=[];pending=[]
    for j in range(1,21):
        k=cfg['parent']+j
        b,p=h.data(k)
        assert t.equal(tr.get_labels(b)!=-100,p[:,:-1])
        row=s.records[str(k)]
        with contextlib.ExitStack() as stack:
            spans=localtimes(tr,stack) if j in (6,14,18) else {}
            a=tick()
            loss=advance(tr,b)
            b0=tick()
        calls.append({n:[x.elapsed_time(y) for x,y in pairs] for n,pairs in spans.items()})
        if j%2:
            h.check.verify(tr,row,b,loss);c=tick()
            u=group(tr,b,loss,row,pending);d=tick()
            rows.append([b0-a,c-b0,d-c])
        else:
            u=group(tr,b,loss,row,pending);c=tick()
            h.check.verify(tr,row,b,loss);d=tick()
            rows.append([b0-a,d-c,c-b0])
        if j%5==0:print('PATH',k,flush=True)
    assert not pending
    fake=u.clone();fake[0,0]^=1
    sample=t.stack([u,u,fake,u])
    assert (sample!=u).flatten(1).any(1).nonzero().flatten().tolist()==[2]
    sums={n:summary(t.stack([T(a[n]).sum() for a in calls if a])) for n in calls[5]}
    z=graphs(tr)
    h.check.verify(tr,row,b,loss)
    return dict(arm='path',item=cfg,endpoint=h.ref.state(tr),timers=rows,ms=sums,group=tensorstats(rows),scalar=z)
def tensorstats(rows):return [summary(x) for x in T(rows)[4:].T]
