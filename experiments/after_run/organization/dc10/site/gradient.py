"""Actual isolated per-use native messages during the ordinary backward pass."""
import os,time,json,contextlib,math
from pathlib import Path
import torch as t
import historical as h
from experiments.after_run.organization.dc_v1.learning import routes,restore
from experiments.after_run.organization.dc_v1.capture import observer
from experiments.after_run.organization.dc_v1.integration import bindings
D="cuda:0"
N=1536
EPS=1e-6
LIMITS=dict(atol=1e-11,rtol=1e-9,native_atol=3e-7,native_rtol=.05)
STRATA=("random","quiet","radial","cancellation","zero","masked","early")
def timer():
    t.cuda.synchronize()
    return time.perf_counter()

def isolate(c,j):
    with t.autocast("cuda",enabled=False):
        dp=c["dpfull"]
        active=t.zeros_like(dp)
        active[...,j]=dp[...,j]
        active[...,N+j]=dp[...,N+j]
        dz=t.autograd.grad(c["pair"],c["z"],active,retain_graph=True)[0]
        return t.autograd.grad(c["z"],c["x"],dz,retain_graph=True)[0].detach()

@contextlib.contextmanager
def observe(block,action):
    records=[]
    with contextlib.ExitStack() as stack:
        def start(m,args):
            records.append(dict(x=args[0],params=(block.ff_proj.weight,block.ff_out.weight,block.ff_norm.weight),
                                width=N,epsilon=EPS))
        def readers(m,args,out):
            c=records[-1]
            c.update(z=args[0],pair=out)
            def incoming(dp):
                hook.remove()
                c["dpfull"]=dp.detach()
                action(c,len(records)-1)
                for name in list(c):del c[name]
            hook=out.register_hook(incoming)
            stack.callback(hook.remove)
        def store(m,args,out):
            c=records[-1]
            c["s"]=out.detach()
            def backward(g):c["bfull"]=g.detach()
            stack.callback(out.register_hook(backward).remove)
        def write(m,args,out):
            c=records[-1]
            def backward(g):c["g"]=g.detach()
            stack.callback(out.register_hook(backward).remove)
        stack.callback(block.ff_norm.register_forward_pre_hook(start).remove)
        for mod,fn in [(block.ff_proj,readers),(block.act,store),(block.ff_out,write)]:
            stack.callback(mod.register_forward_hook(fn).remove)
        yield
        assert records==[{},{}]
