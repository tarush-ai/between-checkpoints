"""Replay unmodified updates. Verify every batch and every available anchor before offline use."""
import inspect
from engine27 import *
def model(tr):
    return {k.removeprefix('transformer.'):p.detach() for k,p in tr.model.named_parameters()}
def runstage(s):
    global output
    from experiments.after_run.organization.dc_v1.learning import restore
    cfg=json.loads(os.environ['DC_ITEM'])
    k=cfg['parent'];tr=s.tr
    assert k==h.dates[0] and tr.cfg.global_train_batch_size==96
    assert h.sha(inspect.getsource(type(tr).get_labels).encode())==json.loads(Path('grant.json').read_bytes())['meta']['labels']
    control=None;inline=False
    ring={};out=[];checks={};dt=[];readout=[];ck=[];cost=[]
    need=set() if control else {step for day in cfg['windows'] for step in range(day,day+21)}
    for step in range(k,h.dates[-1]+1):
        if step!=k:
            b,m=h.data(step)
            assert t.equal(tr.get_labels(b)!=-100,m[:,:-1])
            before=tick()
            loss=restore.advance(tr,b)
            dt.append(tick()-before)
            print('TRAIN_RETURNED',step-k,flush=True)
            before=tick()
            h.check.verify(tr,s.records[str(step)],b,loss)
            ck.append(tick()-before)
        with t.no_grad():
            w=model(tr)
            if step%20==0:
                ref,_=h.snapshot(step)
                assert all(restore.bits(p,ref['model/'+n]) for n,p in tr.model.named_parameters())
                del ref
                checks[step]=h.ref.state(tr)
                print('anchor',step,checks[step],flush=True)
            if step in need:ring[step]={name:p.clone() for name,p in w.items()}
            if step==k:start0=tick()
    elapsed=tick()-start0
    end=h.ref.state(tr)
    h.ref.restore_parent(s)
    assert h.ref.state(tr)==s.parent
    tick()
    base=dict(parent=k,endpoint=end,anchors=checks,train=dt,validation=ck,control=control,inline=cost,restored=s.parent,models=len(ring))
    base['elapsed']=elapsed
    # The original runner staged one of these sources as collect27.py.
    if cfg.get('fresh'):
        assert cfg['windows']==[1680]
        from additional27 import sweep
    elif cfg.get('extended'):
        from expand27 import sweep
    elif cfg.get('repair'):
        from recover27 import sweep
    else:
        from collect27 import sweep
    with t.no_grad():
        public,private=sweep(ring,cfg)
    output=dict(base,science=public),private
