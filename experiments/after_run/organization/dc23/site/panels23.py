"""Post-update P5. Immutable parameter snapshots and separate graph ownership."""
import torch as t,contextlib
from types import SimpleNamespace
from bench21 import tick
from capture19 import patch
from metrics18 import T
import panel22,edits19,instrument
class Image:
    def __init__(self,tr):
        self.tr=tr
        self.model=self
        self.store={k:t.empty_like(p) for k,p in tr.model.named_parameters()}
        self.generation=None
        self.refresh()
    def named_parameters(self):return self.store.items()
    def refresh(self):
        for k,p in self.tr.model.named_parameters():self.store[k].copy_(p.detach())
        self.generation=self.tr.global_step
    def require(self,k):
        if self.generation!=k:raise ValueError('stale')
class Panel:
    def __init__(self,s,c,out,st):
        self.tr=s.tr;self.out=out;self.st=st;self.start=c['parent']
        self.obj,n=panel22.material(s.tr);self.base,m=panel22.material(s.tr);self.copy,r=panel22.material(s.tr)
        assert n==m==r==0
        self.image=Image(s.tr)
        self.copy.tr=self.image
        self.original=instrument.block;self.clean=instrument.oracle.block
        a=tick()
        self.graph=edits19.install(st,self.obj)
        self.out.update(graph_setup=tick()-a,panel_rows=[],stale_rejected=0,snapshots=[],delayed=[])
        self.stream=t.cuda.Stream()
        self.pending=None
    @contextlib.contextmanager
    def original_blocks(self):
        with contextlib.ExitStack() as temp:
            patch(temp,instrument,'block',self.original)
            patch(temp,instrument.oracle,'block',self.clean)
            yield
    def before(self,off,b,scope):
        # Launch an actual previous-state evaluation before the next update.
        if self.pending:
            k,ref=self.pending
            self.image.require(k)
            self.stream.wait_stream(t.cuda.current_stream())
            self.a=t.cuda.Event(enable_timing=True);self.end=t.cuda.Event(enable_timing=True)
            with self.original_blocks(),t.cuda.stream(self.stream):
                self.a.record()
                self.answer=self.copy.acquire('P5')
                self.end.record()
    def after(self,off,b):
        if self.pending:
            k,ref=self.pending
            self.image.require(k)
            self.end.synchronize()
            instrument.compare(self.answer,ref)
            self.out['delayed'].append([k,self.a.elapsed_time(self.end)])
            self.pending=None
        k=self.tr.global_step
        try:self.image.require(k)
        except ValueError:self.out['stale_rejected']+=1
        else:raise AssertionError('accepted stale generation')
        a=tick()
        self.image.refresh()
        self.out['snapshots'].append(tick()-a)
        for j in range(240//self.out['item']['steps']):
            # Allocator pressure between replays without ever freeing captured owners.
            garbage=[t.full((8192,),i,device='cuda',dtype=t.long) for i in range(10)]
            del garbage
            outputs={};dur={}
            for arm in (('graph','prefix','original') if (j+off)%2 else ('original','prefix','graph')):
                with contextlib.ExitStack() as temp:
                    obj=self.base
                    if arm=='original':temp.enter_context(self.original_blocks())
                    if arm=='graph':obj=self.obj;patch(temp,obj,'forward',self.graph)
                    a=tick()
                    outputs[arm]=obj.acquire('P5')
                    dur[arm]=tick()-a
            for arm in ['graph','prefix']:instrument.compare(outputs[arm],outputs['original'])
            self.out['panel_rows'].append([k,*[dur[n] for n in ('original','prefix','graph')]])
        self.pending=k,outputs['original']
    def close(self):
        k,ref=self.pending
        self.image.require(k)
        with self.original_blocks():instrument.compare(self.copy.acquire('P5'),ref)
        assert len(self.out['panel_rows'])==240
        self.out['panel_sums']=T(self.out['panel_rows'])[:,1:].sum(0).tolist()
