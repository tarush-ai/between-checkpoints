"""Short untimed all-microbatch gradient and loss commitments. No array export."""
import torch as t
from head22 import fusedcell
from lab22 import replace,grads
import historical as h
def arm(tr,st,doc):
    cell=fusedcell(tr)
    raw=cell.cell_contents
    doc['ce']=[]
    def loss(*args,**kw):
        result=raw(*args,**kw)
        y=result[0]
        assert y.shape==(48*2047,) and y.dtype==t.float32
        doc['ce'].append(h.ref.td(y))
        return result
    replace(cell,'cell_contents',loss,st)
    micro=tr.train_micro_batch
    def caught(batch,*args,**kwargs):
        assert list(args)+list(kwargs.values())==[196608]
        if doc['ce']:doc['first']=h.ref.td(t.stack([h.check.digest(p.grad) for p in tr.model.parameters()]))
        return micro(batch,*args,**kwargs)
    replace(tr,'train_micro_batch',caught,st)
    clip=tr.optim.clip_grads_and_collect_metrics
    def seal():return h.ref.td(t.stack([h.check.digest(p.grad) for p in tr.model.parameters()]))
    def clipping(*args,**kwargs):
        doc['pre']=seal()
        metrics=clip(*args,**kwargs)
        doc['post']=seal()
        return metrics
    replace(tr.optim,'clip_grads_and_collect_metrics',clipping,st)
    doc['use']=[]
    for i,block in enumerate(tr.model.transformer.blocks):
        def capture(module,op,y,i=i):
            key=[i,h.ref.td(y)]
            doc['use'].append(key)
            def adj(g):key.append(h.ref.td(g))
            y.register_hook(adj)
        st.callback(block.act.register_forward_hook(capture).remove)
def finish(doc):
    assert len(doc['ce'])==2 and len(doc['use'])==32
    assert all(len(r)==3 and r[0]==(i%16) for i,r in enumerate(doc['use']))
    assert set(doc)=={'ce','use','first','pre','post'}
    doc['use']=h.digest(doc['use'])

