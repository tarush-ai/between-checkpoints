"""Equal-work paired service. Retain only authenticated, redacted observations."""
import time,contextlib,copy,json,os,math
import torch as t
import historical as h,lab22,components21,proof22,bench21 as base
from bench21 import tick

def record(tr,b,loss,expected,strict):
    # Reconstruct the actual state on both paths. A U record cannot borrow D's successor.
    row=copy.deepcopy(expected)
    parts=h.check.fields(tr,b)
    words=t.stack(list(parts.values())).tolist()
    for path,word in zip(parts,words):
        z=row
        *sub,n=path.split('/')
        for k in sub:z=z[k]
        z[n]=bytes(word).hex()
    row.update(groups=json.loads(json.dumps(tr.optim.state_dict()['param_groups'])),loss=float(loss))
    assert row['input']==expected['input'] and row['mask']==expected['mask']
    h.check.verify(tr,expected if strict else row,b,loss)
    if strict:
        assert json.dumps(row,sort_keys=True)==json.dumps(expected,sort_keys=True)
        return expected
    return row

class Track:
    def __init__(self,tr,st):
        self.tr=tr;self.ps=list(tr.model.parameters());self.g=None
        clip=tr.optim.clip_grads_and_collect_metrics
        def spy(*a,**kw):
            res=clip(*a,**kw)
            self.g=res['total_grad_norm'].detach().cuda().reshape(()).clone()
            return res
        lab22.replace(tr.optim,'clip_grads_and_collect_metrics',spy,st)
    @t.no_grad()
    def start(self):
        self.g=None
        self.before=[p.detach().clone() for p in self.ps]
    @t.no_grad()
    def finish(self):
        assert self.g is not None
        d=t.stack([(p.double()-before.double()).square().sum() for p,before in zip(self.ps,self.before)]).sum().sqrt()
        self.before=None
        z=t.stack([self.g.double(),(1/(self.g+1.e-6)).clamp(max=1).double(),d])
        assert z.isfinite().all()
        return z.tolist()

def run(s,c,out,st):
    tr=s.tr;count=c['steps'];warm=c['warm'];k0=c['parent']
    strict=c['line']=='D';obs=c['observer']=='p2';audit=c['tag']=='audit'
    assert k0==tr.global_step and 0<=warm<count
    a=tick()
    batches=[base.decode(k0+i+1) for i in range(count)]
    out.update(stage_s=tick()-a,proof=[],records=[],field_tests=[],format='step valid train checks loss lr arm post total grad clip movement'.split())
    a=tick()
    track=Track(tr,st)
    lane=None
    if obs:
        from service24 import Service
        lane=Service(s,c,out,st)
    out.update(observer_setup_s=tick()-a)
    mismatches=[]
    for j,b in enumerate(batches):
        k=k0+j+1;expect=s.records[str(k)]
        if j==warm:
            if lane:lane.drain()
            tick();t.cuda.reset_peak_memory_stats();wall=tick()
        with contextlib.ExitStack() as scope:
            if j==0 or audit:
                proof={};proof22.arm(tr,scope,proof)
            start=time.perf_counter()
            track.start()
            if lane:lane.begin(k,b)
            armed=tick()
            try:m=lab22.advance(tr,b)
            finally:
                if lane:lane.detach()
            train=tick()
            loss=m['train/CrossEntropyLoss']
            if j==0 or audit:proof22.finish(proof);out['proof'].append(proof)
            actual=record(tr,b,loss,expect,strict)
            # Independent check against historical D, diagnostic for U-local.
            mismatches.append(components21.check(tr,b,loss,expect))
            norms=track.finish()
            verified=tick()
            if lane:lane.end(k,b,actual,loss)
            end=time.perf_counter()
        out['rows'].append([k,out['bank']['rows'][j][2],train-armed,verified-train,loss,tr.optim.param_groups[0]['lr'],armed-start,end-verified,end-start,*norms])
        if j==0 or j%5==4:print('STEP',k,flush=True)
    if lane:lane.close()
    final=tick()
    out.update(wall_s=final-wall,drain_s=final-end,peak=t.cuda.max_memory_allocated(),reserved=t.cuda.max_memory_reserved(),component_test=components21.finish(mismatches),endpoint=h.ref.state(tr))
    assert tr.global_step==k0+count
    if strict:assert out['component_test']['exact_all']==count and h.ref.environment()==s.native
    else:assert not t.are_deterministic_algorithms_enabled() and 'CUBLAS_WORKSPACE_CONFIG' not in os.environ
    if c['arm']=='combined':assert out['policy']['rotary_checks']==[[0,0]]*64
    if c.get('recovery'):
        from service24 import full_identity
        full_identity(tr,out)
    print('FINISHED',c['tag'],c['arm'],c['observer'],count,flush=True)
