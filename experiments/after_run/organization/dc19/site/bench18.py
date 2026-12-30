"""Unchanged Reference updates in an isolated role. No continuation choices."""
from pathlib import Path
import hashlib,os,time,json,inspect
import torch as t
import historical as h
from experiments.after_run.organization.dc_v1.learning.restore import advance
def tick():
    t.cuda.synchronize()
    return time.perf_counter()
def publish(path,data):
    tmp=path.with_suffix('.tmp')
    with tmp.open('xb') as fp:
        fp.write(data);fp.flush();os.fsync(fp.fileno())
    os.link(tmp,path)
    tmp.unlink()
    fd=os.open(path.parent,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
    assert path.read_bytes()==data
def save(tr,k):
    from contract import View
    import state04
    start=tick()
    view=View("dc19-"+str(os.getpid()),k,'post_update',k,tr.model,tr.optim,None,t.cuda.current_stream())
    tensors,meta=h.joint.export(tr,view)
    tier='full' if k%240==0 else 'weights'
    if tier=='weights':
        tensors={n:v for n,v in tensors.items() if n.startswith('model/')}
        for n in state04.FULL:meta.pop(n)
    path=Path('c'+str(k))
    writer=state04.Writer(path,k-1,tier=tier,slots=2,sync=True)
    try:writer.capture(k,tensors,meta)
    finally:pins=writer.close()
    desc=(path/f'{k}.json').read_bytes()
    assert h.sha(desc)==pins[k]
    j=json.loads(desc)
    assert j['sha256']==h.inputs['snap'+str(k)][1]['sha256'],('anchor',k)
    seal=dict(step=k,descriptor=pins[k],snapshot=j['sha256'],tier=tier,bytes=j['bytes'])
    publish(path/'sealed',json.dumps(seal,sort_keys=True).encode())
    return dict(seal,write=writer.writes[0],capture=writer.events[0],elapsed=tick()-start)
def runstage(s):
    global output
    tr=s.tr
    cfg=json.loads(os.environ['DC_ITEM'])
    origin=h.dates[0]
    meta=json.loads(Path('grant.json').read_bytes())['meta']
    assert h.sha(inspect.getsource(type(tr).get_labels).encode())==meta['labels']
    shapes={n:list(p.shape) for n,p in tr.model.named_parameters()}
    assert len(shapes)==99 and shapes['transformer.wte.weight']==shapes['transformer.ff_out.weight']==[50304,384]
    assert all(shapes[f'transformer.blocks.{l}.'+n+'.weight']==a for l in range(16)
        for n,a in [('att_proj',[1152,384]),('attn_out',[384,384]),('ff_proj',[3072,384]),('ff_out',[384,1536])])
    assert tr.cfg.device_train_microbatch_size==48 and tr.cfg.global_train_batch_size==96
    if cfg['mode']=='diagnostic':
        if cfg.get('arm') in ('p0','p2','p3','sync','pool','prefix'):
            from capture19 import measure
        elif cfg.get('arm')=='mechanism':
            from mechanism19 import measure
        elif cfg.get('arm')=='graph':
            from edits19 import measure
        elif cfg.get('arm')=='deferred':
            from deferred19 import measure
        elif cfg.get('arm')=='challenge':
            from resolve19 import measure
        elif cfg.get('arm')=='path':
            from path19 import measure
        elif cfg.get('arm')=='numeric':
            from numeric18 import measure
        else:
            from diagnostic18 import measure
        output=measure(s,cfg,meta)
        h.ref.restore_parent(s)
        return
    verify=h.check.verify
    rows=[];saves=[];n=cfg['steps'];warm=cfg['warm']
    assert n-warm in (20,240)
    for offset in range(1,n+1):
        if offset==warm+1:
            t.cuda.synchronize()
            t.cuda.reset_peak_memory_stats()
            begin=time.perf_counter()
        start=time.perf_counter()
        k=origin+offset
        b,pred=h.data(k)
        # Same shifted loss support and same ordered data for both passes.
        labels=tr.get_labels(b)
        assert labels.shape==(96,2047) and t.equal(labels!=-100,pred[:,:-1])
        valid=int(pred.sum())
        assert valid%2047==0
        loaded=tick()
        loss=advance(tr,b)
        computed=tick()
        verify(tr,s.records[str(k)],b,loss)
        checked=tick()
        if k%20==0:
            snapshot=save(tr,k)
            saves.append(snapshot)
            print('SEALED',k,snapshot['snapshot'],snapshot['elapsed'],flush=True)
        now=tick()
        rows.append([k,valid,loaded-start,computed-loaded,checked-computed,now-checked,now-start])
    end=tick()
    peak=t.cuda.max_memory_allocated()
    reserved=t.cuda.max_memory_reserved()
    state=h.ref.state(tr)
    if cfg['mode']=='restore':
        assert cfg['endpoint']==state and origin==27120
        print('COLD RESTORE MATCH',state,flush=True)
    assert len(saves)==n//20
    assert tr.global_step==h.dates[-1] and h.ref.environment()==s.native
    # No per-position or per-address training data leave the GPU host.
    output=dict(item=cfg,origin=s.parent,endpoint=state,environment=s.native,
        graph=shapes,elapsed=end-begin,drain=end-now,peak=peak,reserved=reserved,
        saves=saves,rows=rows,format=['W','targets','data_s','trainer_s','parity_s','save_s','step_s'])
    h.ref.restore_parent(s)
    print('WINDOW',origin,n,warm,end-begin,peak,state,flush=True)
