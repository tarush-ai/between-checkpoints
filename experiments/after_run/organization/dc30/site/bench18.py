"""Natural one-step forecasts, then untouched anchor, sham and controlled siblings."""
import inspect
from focus30 import *
from controls30 import model,gate,pilot
from displace30 import record,conclude
def runstage(s):
    global output
    from experiments.after_run.organization.dc_v1.learning import restore
    cfg=json.loads(os.environ['DC_ITEM'])
    k=cfg['parent'];tr=s.tr
    audit_only=cfg.get('audit_only',False)
    assert k==h.dates[0] and tr.cfg.global_train_batch_size==96 and cfg['siblings']==(0 if audit_only else 14)
    assert h.sha(inspect.getsource(type(tr).get_labels).encode())==json.loads(Path('grant.json').read_bytes())['meta']['labels']
    j=units(receipt('nom')['rows']);guard=basic()
    for l,u in enumerate(j):valid(l,u)
    def clone():return {n:p.double().clone() for n,p in model(tr).items()}
    with t.no_grad():start=clone()
    inputs=[];movement=[];steps=[];times=[]
    for n in range(1,21):
        batch,m=h.data(k+n)
        assert t.equal(tr.get_labels(batch)!=-100,m[:,:-1])
        x=batch['input_ids']
        if n<=6:
            ix=m[:,63].nonzero().flatten()[:8]
            assert len(ix)==8 and m[ix,:2047].all()
            inputs.append(x[ix,:65].clone())
            with t.no_grad():
                short=x[ix[:4]]
                val=record(model(tr),short,303400+k+n)
                head=tr.model.transformer.ff_out.weight.detach().clone()
        begin=tick()
        loss=restore.advance(tr,batch)
        print('TRAIN_RETURNED',n,flush=True)
        t1=tick()
        h.check.verify(tr,s.records[str(k+n)],batch,loss)
        times.append([t1-begin,tick()-t1])
        if n==1:first=h.ref.state(tr)
        if n<=6:
            with t.no_grad():
                scratch,info=conclude(model(tr),short,val)
                move=(tr.model.transformer.ff_out.weight-head).double().norm()
                info.update(nstep=k+n,dose=move,valid=m.sum())
                movement.append(scratch.float())
                steps.append(info)
                del head,short,val
    with t.no_grad():
        ref,_=h.snapshot(k+20)
        assert all(restore.bits(p,ref['model/'+name]) for name,p in tr.model.named_parameters())
        del ref
        endpoint=h.ref.state(tr)
        close=clone()
    h.ref.restore_parent(s)
    print('ANCHOR',k,endpoint,flush=True)
    if audit_only:
        from orthogonal30 import vector,summary
        old=receipt('orig')
        earlier=prior('orig')
        assert old['parent']==k and old['first']==first and old['endpoint']==endpoint and old['restored']==h.ref.state(tr)
        with t.no_grad():
            x=t.cat(inputs)
            rows=vector(start,x[:,:64],x[:,64],j,(old['rows'],earlier['start']))
            panel=t.cat(movement)
            gap=(panel[:,0]-panel[:,1]-earlier['motion']).abs().amax(0)
            assert gap.max()<1e-4 and gap[8]<1e-6
            result=summary([dict(k=k,rows=rows)])
            result.update(parent=k,first=first,endpoint=endpoint,train=times,siblings=0,motion_gap=gap,
                          matching=[u['sampled'] for u in steps])
            output=result,dict(individual=panel)
        return
    marks=gate(s,k,first,j)
    print('PARITY',k,flush=True)
    calibrated=pilot(s,k,first)
    h.ref.restore_parent(s)
    print('SUPPORT',k,calibrated['pool'],flush=True)
    with t.no_grad():
        x=t.cat(inputs)
        assert t.unique(x,dim=0).size(0)==len(x)
        table,store=views(start,close,x[:,:64],x[:,64],j)
        panel=t.cat(movement)
        store.update(motion=(panel[:,0]-panel[:,1]),individual=panel)
        assert all(a.isfinite().all() for a in store.values())
        audit=dict(parent=k,first=first,endpoint=endpoint,restored=h.ref.state(tr),guard=guard,
            train=times,rows=table,displacement=steps,route=marks,trial=calibrated,
            siblings=3+calibrated['used'],positions=len(x),support=0)
        output=audit,store
