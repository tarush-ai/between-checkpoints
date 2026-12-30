"""Lossless swap. DMA copies only. No host tensor arithmetic."""
import torch as t
def pack(x):
    if not x.is_cuda or x.nbytes<100_000_000 or x.nbytes>1_000_000_000:return x
    buf=t.empty_strided(x.size(),x.stride(),dtype=x.dtype,device='cpu',pin_memory=True)
    buf.copy_(x.detach(),non_blocking=True)
    return (buf,x.device)
def unpack(item):
    if isinstance(item,tuple):
        buf,dev=item
        return t.empty_strided(buf.size(),buf.stride(),dtype=buf.dtype,device=dev).copy_(buf,non_blocking=True)
    return item
def attach(tr):
    step=tr.train_step
    def wrapped(*args,**kwargs):
        with t.autograd.graph.saved_tensors_hooks(pack,unpack):
            return step(*args,**kwargs)
    tr.train_step=wrapped
