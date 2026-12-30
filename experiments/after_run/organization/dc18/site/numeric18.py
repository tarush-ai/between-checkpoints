"""Post hoc sign audit on unchanged discovery rows, without exporting any row."""
from contextlib import ExitStack
import torch as t
import historical as h
from bench18 import advance
from micro18 import _products
D='cuda'
class Signs:
    def __init__(self):
        self.visible=t.tensor(h.doc('dataset')['availability'],device=D,dtype=t.bool).view(16,1536)
        self.buf=t.empty((48*16,1536),device=D)
        self.tmp=t.empty_like(self.buf)
        self.names='eligible exact_pair_diff guarded64 regular_guard32 tiled_guard32 regular_wrong tiled_wrong opposed regular_silent tiled_silent neither_resolved64 finite_failure regular_missed_guard tiled_missed_guard exact_zero64 nonzero_vs_zero_r nonzero_vs_zero_t'.split()
        self.seen=[]
    @t.no_grad()
    def audit(self,x,g,l,mu):
        assert x.shape==g.shape==(48,2048,1536) and x.dtype==g.dtype==t.bfloat16
        ok=self.visible[l][None,:]&self.active[mu*48:mu*48+48,None]
        prod=x.double()*g.double()
        ref=-prod.sum(1)
        scale=prod.abs().sum(1)
        standard=-(x.float()*g.float()).sum(1)
        _products[(768,24)](x.contiguous(),g.contiguous(),self.buf,self.tmp,98304,64,128,num_warps=4)
        tiled=self.buf.view(48,16,1536).sum(1)
        assert t.isfinite(ref).all() and t.isfinite(scale).all()
        # Conservative roundoff screen for a 2048-term FP32 sum, including
        # product, subnormal slack, and cross-check against FP64 uncertainty.
        bound=scale*(2050*2.**-24/(1-2050*2.**-24))+4096*2.**-126
        certain=ref.abs()>scale*(2050*2.**-53/(1-2050*2.**-53))
        finite=t.isfinite(standard)&t.isfinite(tiled)
        different=(standard!=tiled)
        r=standard.double()*ref<0
        f=tiled.double()*ref<0
        gr=standard.abs().double()<=bound
        gt=tiled.abs().double()<=bound
        masks=[ok,different,certain,gr,gt,certain&r,certain&f,standard.double()*tiled.double()<0,
              certain&(standard==0),certain&(tiled==0),~certain,~finite,certain&r&~gr,certain&f&~gt,
              ref==0,(ref==0)&(standard!=0),(ref==0)&(tiled!=0)]
        self.seen.append((t.stack(masks)&ok).sum((1,2)))
    def attach(self,s,b,stack):
        self.active=b['instance_mask']
        visits=[]
        for i,block in enumerate(s.tr.model.transformer.blocks):
            def grab(mod,args,out,i=i):
                mu=len(visits)//16
                assert len(visits)%16==i and mu<2
                visits.append((mu,i))
                a=out.detach()
                def back(g):self.audit(a,g.detach(),i,mu)
                stack.callback(out.register_hook(back).remove)
            stack.callback(block.act.register_forward_hook(grab).remove)
def measure(s,cfg,meta):
    a=Signs()
    parent=cfg['parent']
    assert cfg['steps']==20
    t.cuda.reset_peak_memory_stats()
    for j in range(1,21):
        k=parent+j
        b,pred=h.data(k)
        assert t.equal(pred[:,:-1],s.tr.get_labels(b)!=-100)
        with ExitStack() as stack:
            a.attach(s,b,stack)
            loss=advance(s.tr,b)
        h.check.verify(s.tr,s.records[str(k)],b,loss)
        assert len(a.seen)==j*32
        if j%5==0:print('CHECKED',k,flush=True)
    assert h.ref.state(s.tr)==cfg['endpoint'] and h.ref.environment()==s.native
    counts=t.stack(a.seen).view(20,32,-1).sum(1)
    return dict(item=cfg,arm='numeric',endpoint=cfg['endpoint'],peak=t.cuda.max_memory_allocated(),
         columns=a.names,by_step=counts.tolist(),counts=dict(zip(a.names,counts.sum(0).tolist())))
