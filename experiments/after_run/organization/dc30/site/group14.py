"""Group upstream cut in the native joint graph. Never edits the incoming skip."""
import contextlib,copy
from common11 import *
from experiments.after_run.organization.dc_v1.learning import restore
def vjp(y,x,q):return t.autograd.grad(y,x,q,retain_graph=True)[0]
@contextlib.contextmanager
def installed(block,index,use,pred,rejoin=False):
    records=[];ctx=[]
    def enter(mod,args):
        x,=args
        assert x.shape==(48,2048,384)
        ctx.append(dict(x=x))
    def hook(mod,args,y):
        k=len(ctx)-1
        x=ctx[-1]["x"]
        z=args[0]
        w=block.ff_proj.weight
        norm=block.ff_norm
        gain=norm.weight
        link=copy.copy(norm)
        link._parameters=dict(norm._parameters,weight=gain.detach())
        zprime=link.forward(x)
        assert restore.bits(zprime,z)
        window=slice(k*48,(k+1)*48)
        mask=use[window]
        valid=pred[window]
        select=t.zeros((1536,),dtype=t.bool,device=D)
        select[index]=True
        cols=t.cat([select,select])
        class Edge(t.autograd.Function):
            @staticmethod
            def forward(o,value,readers,gain):return y.detach()
            @staticmethod
            def backward(o,dp):
                with t.autocast("cuda",enabled=False):
                    assert not dp[~valid].any()
                    cut=dp.masked_fill(mask[...,None]&cols,0)
                    chosen=dp-cut
                    assert t.equal(dp,cut+chosen)
                    wrong=dp.new_zeros((),dtype=t.float64)
                    if rejoin:
                        # Negative fixture only. Never deliver this derivative to Adam.
                        swapped=chosen[...,index].roll(1,-1)
                        wrong=(swapped.double()-chosen[...,index].double()).norm()
                        assert wrong>0
                        cut=t.where(mask[...,None]&cols,dp,cut)
                    dz=vjp(y,z,cut)
                    full=vjp(y,z,dp)
                    piece=vjp(y,z,chosen)
                    dw=vjp(y,w,dp)
                    dn=vjp(z,gain,full)
                    raw=vjp(z,x,full)
                    send=vjp(z,x,piece)
                    remain=vjp(zprime,x,dz)
                    # Rebuild the linear map with its own leaves and a product-side split.
                    # Route parameter gradients using all cotangents. Only z receives a subset.
                    with t.enable_grad():
                        a=z.detach().requires_grad_()
                        b=w.detach().requires_grad_()
                        clone=t.nn.functional.linear(a.to(y.dtype),b.to(y.dtype))
                        assert t.equal(clone,y)
                        up,gate=dp.chunk(2,-1)
                        alt=[]
                        for operand in (up,gate):
                            repl=operand.clone()
                            repl[...,index]=t.where(mask[...,None],0.,operand[...,index])
                            alt.append(repl)
                        independent=t.cat(alt,-1)
                        if rejoin:independent=independent+chosen
                        assert t.equal(independent,cut)
                        zz=vjp(clone,a,independent)
                        ww=vjp(clone,b,dp)
                        assert t.equal(zz,dz) and t.equal(ww,dw)
                        alias=x.detach().requires_grad_()
                        with t.autocast("cuda",dtype=t.bfloat16):other=norm.forward(alias)
                        assert t.equal(other,z)
                        assert t.equal(vjp(other,alias,zz),remain)
                        assert t.equal(vjp(other,gain,vjp(clone,a,dp)),dn)
                    delta=raw.double()-remain.double()
                    err=delta-send.double()
                    assert not send[~mask].any() and not delta[~mask].any()
                    records.append(t.stack([send.double().norm(),delta.norm(),err.norm(),raw.double().norm(),
                        (delta*send).sum(),chosen.double().norm(),dw.double().norm(),dn.double().norm(),mask.sum(),(send.double()*remain.double()).sum(),remain.double().square().sum(),wrong]))
                return dz,dw,dn
        return Edge.apply(zprime,w,gain)
    with contextlib.ExitStack() as stack:
        stack.callback(block.ff_norm.register_forward_pre_hook(enter).remove)
        stack.callback(block.ff_proj.register_forward_hook(hook).remove)
        yield records
        assert len(records)==len(ctx)==2

